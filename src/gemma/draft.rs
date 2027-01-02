// The draft model of Gemma 4 (mtp-*.gguf, gemma4-assistant): kernels/gemmad.cpp. Four layers of 1024 numbers without keys of their own: they look at
// those the model has written. From the last token and what the model had in mind behind the one before it comes a guess, and what it takes for
// the next one. All guesses of a row look from the same place, that of the last token. Both engines use it.
use super::{far, kvq, turns, unit, units, Attn, FAR, NEAR, UNITS, VOCAB};
use crate::gguf::Gguf;
use crate::hip::{self, Kernel, Module, Ptr, Stream};
use crate::muse::mixed;
use crate::muse::model::{run_jobs, Loader, Mat};
use crate::run::Sampling;
use crate::signs::Signs;
use std::sync::atomic::{AtomicU32, Ordering::*};

const H: usize = 1024;
const MIDDLE: usize = 8192;
const LAYERS: usize = 4;
const PARTS: usize = 4; // groups that share the columns of a matrix that ends in H rows
const MIDDLE_SCALE: f32 = 16.0; // 1 / MID in kernels/gturn.h
/// Most guesses in a row.
pub const MOST: usize = 15;
const BIG: usize = 32; // columns of the output matrix that keep 8 bits, see kernels/signs.h
const AHEAD: usize = 2; // guesses that are queued before it is known whether the ones before them are worth it

/// How likely a guess and all before it have to be right: `bar` for the row to go on, and `ready` for one that is worked out anyway, because it was
/// queued ahead: it costs nothing more, as long as there are no more than `narrow` guesses, with which a pass still has the faster kernels.
#[derive(Clone, Copy)]
pub struct Eager { pub bar: f32, pub ready: f32, pub ahead: usize, pub narrow: usize }
impl Eager {
    /// Without the difference. For the 26B, whose passes take a third of the time: there every further guess costs as much as it brings.
    pub fn plain(bar: f32) -> Eager { Eager { bar, ready: bar, ahead: AHEAD, narrow: MOST } }
}

struct Layer { norm: Ptr, q_norm: Ptr, post: Ptr, ffn_norm: Ptr, ffn_post: Ptr, q: Mat, out: Mat, pair: [Mat; 2], down: Mat, scale: f32 }
#[derive(Clone, Copy)]
struct Kernels { put: Kernel, enter: Kernel, mix: Kernel, ffn: Kernel, turn: Kernel, prep: [Kernel; 5], look: [Kernel; 5], join: [Kernel; 5], planes: Kernel, signs: Kernel, finalists: Kernel, draw: Kernel }
struct Scratch { word: Ptr, next: Ptr, h: Ptr, x: Ptr, y: Ptr, mid: Ptr, part: Ptr, dots: Ptr, look: Ptr, best: Ptr, scores: Ptr, ids: Ptr, last: Ptr }
pub struct Draft { signs: Signs, layers: Vec<Layer>, enter: Mat, leave: Mat, head: Mat, norm: Ptr, turns: Ptr, heads: usize, wide: usize, k: Kernels, _module: Module, sc: Scratch, host: *mut [AtomicU32; 16], pub vram: usize }
unsafe impl Send for Draft {}
unsafe impl Sync for Draft {}

// kernel arguments, as in kernels/gemmad.cpp, mix.h and gturn.h
#[repr(C)] #[derive(Clone, Copy)] struct Put { ids: Ptr, top: Ptr, token: u32, last: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Enter { word: Ptr, state: Ptr, x: Ptr, n: i32, whole: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct FormatMat { w: Ptr, rows: i32, fmt: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Formats { m: [FormatMat; 3], x: Ptr, y: Ptr, t: i32, k: i32, stride: i32, limit: i32, scale: f32, parts: i32, bend: i32, pad: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Turn { y: Ptr, wy: Ptr, h: Ptr, wx: Ptr, x: Ptr, scale: f32, parts: i32 }

#[repr(C)] #[derive(Clone, Copy)] struct Planes { s: Signs, x: Ptr, look: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Sift { s: Signs, look: Ptr, best: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Finalists { m: FormatMat, best: Ptr, x: Ptr, y: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Draw { v: Ptr, best: Ptr, ids: Ptr, token: Ptr, host: Ptr, n: i32, own: i32, inv_temp: f32, top_p: f32, u: f32, top_k: i32 }

/// What the model lends its draft model for a row of guesses.
pub struct Lent<'a> {
    pub s: &'a Stream, /// hands the GPU what is queued
    pub flush: &'a dyn Fn(), /// see stamps.rs
    pub stamp: &'a dyn Fn(&'static str), /// queues the word of the token at the first address, FP32, to the second
    pub word: &'a dyn Fn(Ptr, Ptr), /// what went into the output matrix for the token before, and whether that is FP32
    pub state: (Ptr, bool), /// the arguments of its last layers' attention, near and far, for one token
    pub keys: [Attn; 2], /// in which form the layers far keep them
    pub kv: crate::run::Kv,
}

pub fn bin(p: f32) -> usize { ((p * 10.0) as usize).min(9) }
impl Draft {
    /// Whether this is the draft model of a Gemma of this width.
    pub fn fits(g: &Gguf, wide: usize) -> bool { g.int("gemma4-assistant.embedding_length_out") == Some(wide as i64) }
    pub fn load(g: &Gguf, wide: usize, heads: usize, threads: usize) -> Result<Draft, String> {
        if !Draft::fits(g, wide) { return Err("this draft model belongs to another model".into()); }
        for (k, want) in [("nextn_predict_layers", LAYERS), ("embedding_length", H), ("feed_forward_length", MIDDLE), ("attention.head_count", heads), ("attention.key_length", FAR), ("attention.key_length_swa", NEAR), ("attention.sliding_window", super::WINDOW)] {
            let found = g.int(&format!("gemma4-assistant.{k}"));
            if found != Some(want as i64) { return Err(format!("this draft model has {k} = {found:?}; only one with {want} is supported")); }
        }
        let mut l = Loader::new(g);
        let mut layers = vec![];
        for i in 0..LAYERS {
            let n = |x: &str| format!("blk.{i}.{x}.weight");
            let d = if i + 1 == LAYERS { FAR } else { NEAR };
            layers.push(Layer {
                norm: l.floats(&n("attn_norm"), H)?, q_norm: l.floats(&n("attn_q_norm"), d)?, post: l.floats(&n("post_attention_norm"), H)?, ffn_norm: l.floats(&n("ffn_norm"), H)?, ffn_post: l.floats(&n("post_ffw_norm"), H)?,
                q: l.few(&n("attn_q"), H, heads * d)?, out: l.few(&n("attn_output"), heads * d, H)?, pair: [l.few(&n("ffn_gate"), H, MIDDLE)?, l.few(&n("ffn_up"), H, MIDDLE)?], down: l.few(&n("ffn_down"), MIDDLE, H)?,
                scale: g.floats(&n("layer_output_scale"))?[0],
            });
        }
        let (enter, leave) = (l.few("nextn.pre_projection.weight", 2 * wide, H)?, l.few("nextn.post_projection.weight", H, wide)?);
        let (head, norm) = (l.few("token_embd.weight", H, VOCAB)?, l.floats("output_norm.weight", H)?);
        run_jobs(g, std::mem::take(&mut l.jobs), threads)?;
        let module = Module::load(hip::gpu().gemmad(wide == super::moe::model::H))?;
        let m = |n: &str| module.get(n);
        // for the layers near, then for the layer far with keys as they are and in fewer bits
        let far = |n: &str| -> [Kernel; 5] { std::array::from_fn(|i| if i == 0 { m(&format!("{n}_near")) } else { m(&format!("{n}_far{}", kvq::NAMES[i - 1])) }) };
        let k = Kernels { put: m("g_put"), enter: m("g_enter"), mix: m("d_mix8"), ffn: m("d_mix8_ffn"), turn: m("g_turn"), prep: far("a_prep"), look: far("a"), join: [m("a_join_near"), m("a_join_far"), m("a_join_far_back"), m("a_join_far_back"), m("a_join_far_back")], planes: m("d_planes"), signs: m("d_signs"), finalists: m("g_finalists"), draw: m("d_draw_final") };
        let mut vram = l.vram;
        let mut get = |n: usize| -> Result<Ptr, String> { let n = n.next_multiple_of(4096); vram += n; hip::try_malloc(n).map_err(|e| format!("not enough VRAM for the draft model: {e}")) };
        let part = UNITS * heads * FAR * 4;
        let sc = Scratch { word: get(wide * 4)?, next: get(wide.next_multiple_of(32) * 4)?, h: get(H * 4)?, x: get(2 * wide.max(H) * 2)?, y: get((heads * FAR).max(PARTS * 16 * H) * 4)?, mid: get((heads * FAR).max(MIDDLE) * 2)?, part: get(part)?, dots: get(part / NEAR * 2)?, look: get(4096)?, best: get(VOCAB / 256 * 4)?, scores: get(VOCAB / 256 * 4)?, ids: get(4096)?, last: get(4096)? };
        let turn = turns(g, "gemma4-assistant")?;
        let turns = get(turn.len() * 8)?;
        let s = Stream::new();
        s.copy_h2d(turns, turn.as_ptr() as _, turn.len() * 8);
        s.sync();
        let signs = {
            let table = g.tensor("token_embd.weight")?;
            let mut buf = crate::gguf::Aligned::new();
            let d = g.read(table, 0, VOCAB * H, &mut buf)?;
            let one = d.len() / VOCAB;
            crate::signs::of_rows(&s, [VOCAB, H, BIG], norm, threads, &mut vram, &|r, to| for (b, to) in d[r * one..][..one].chunks_exact(mixed::bytes(table.ty)).zip(to.chunks_exact_mut(256)) { for (t, v) in to.iter_mut().zip(mixed::weights(table.ty, b)) { *t = v as f32; } })
        };
        Ok(Draft { signs, layers, enter, leave, head, norm, turns, heads, wide, k, _module: module, sc, host: hip::try_host_alloc(MOST * 64, true)? as _, vram })
    }
    fn mul(&self, s: &Stream, m: &Mat, x: Ptr, y: Ptr, scale: f32, parts: usize) {
        debug_assert_eq!(m.k / 32 % (8 * parts), 0);
        s.launch(self.k.mix, (m.n.div_ceil(hip::gpu().mix_rows()) as u32, parts as u32), 256, &self.args(&[*m], x, y, m.n, scale, parts));
    }
    fn args(&self, m: &[Mat], x: Ptr, y: Ptr, stride: usize, scale: f32, parts: usize) -> Formats {
        let mats = std::array::from_fn(|i| m.get(i).map_or(FormatMat { w: 0, rows: 1 << 30, fmt: 0 }, |m| FormatMat { w: m.w, rows: m.n as i32, fmt: mixed::kernel_format(m.ty) as i32 }));
        Formats { m: mats, x, y, t: 1, k: m[0].k as i32, stride: stride as i32, limit: m.iter().map(|m| m.rows).sum::<usize>() as i32, scale, parts: parts as i32, bend: 0, pad: 0 }
    }
    /// Queues guess `i` of a row that looks from position `pos`. `u`: the random number the model draws with there.
    fn step(&self, l: &Lent, i: usize, pos: usize, sp: &Sampling, u: f32) {
        let (s, k, sc) = (l.s, &self.k, &self.sc);
        let ids = sc.ids + (i * 4) as Ptr;
        (l.stamp)("-before a guess");
        (l.word)(ids, sc.word);
        let (state, whole) = if i == 0 { l.state } else { (sc.next, true) };
        s.launch(k.enter, ((self.wide / 256) as u32, 1), 256, &Enter { word: sc.word, state, x: sc.x, n: self.wide as i32, whole: whole as i32 });
        self.mul(s, &self.enter, sc.x, sc.h, 1.0, 1);
        let turn = |y: Ptr, wy: Ptr, wx: Ptr, scale: f32| s.launch(k.turn, (1, 1), 256, &Turn { y, wy, h: sc.h, wx, x: sc.x, scale, parts: PARTS as i32 });
        turn(0, 0, self.layers[0].norm, 1.0);
        (l.stamp)("draft: enter");
        for (j, b) in self.layers.iter().enumerate() {
            let f = (j + 1 == LAYERS) as usize;
            let (d, lanes) = ([NEAR, FAR][f], [256, 512][f]);
            let (u0, parts) = units(pos, 1, f == 1);
            let from = &l.keys[f];
            let which = if f == 0 { 0 } else { 1 + kvq::which(l.kv) };
            let a = Attn { y: sc.y, wq: b.q_norm, turns: self.turns + (f * NEAR / 2 * 8) as Ptr, part: sc.part, dots: sc.dots, x: sc.mid, tops: sc.last, pos: pos as i32, t: 1, unit: unit(pos, f == 1) as i32, u0: u0 as i32, parts: parts as i32, ..*from };
            self.mul(s, &b.q, sc.x, sc.y, 1.0, 1);
            (l.stamp)("draft: q");
            s.launch(k.prep[which], (self.heads as u32, 1), d as u32, &a);
            s.launch(k.look[which], ((self.heads / [2, 8][f] * parts) as u32, 1), lanes, &a);
            s.launch(k.join[which], (self.heads as u32, 1), d as u32, &a);
            (l.stamp)(["draft: attention near", "draft: attention far"][f]);
            self.mul(s, &b.out, sc.mid, sc.y, 1.0, PARTS);
            turn(sc.y, b.post, b.ffn_norm, 1.0);
            (l.stamp)("draft: out, turn");
            s.launch(k.ffn, ((MIDDLE / hip::gpu().mix_rows()) as u32, 1), 256, &self.args(&b.pair, sc.x, sc.mid, MIDDLE, 1.0, 1));
            self.mul(s, &b.down, sc.mid, sc.y, MIDDLE_SCALE, PARTS);
            turn(sc.y, b.ffn_post, self.layers.get(j + 1).map_or(self.norm, |x| x.norm), b.scale);
            (l.stamp)("draft: ffn");
        }
        let n = (VOCAB / 256) as u32;
        let (look, best) = (sc.look, sc.best);
        s.launch(k.planes, (1, 1), (H / 32) as u32, &Planes { s: self.signs, x: sc.x, look });
        s.launch(k.signs, (n, 1), 128, &Sift { s: self.signs, look, best });
        s.launch(k.finalists, (n, 1), 32, &Finalists { m: FormatMat { w: self.head.w, rows: self.head.n as i32, fmt: mixed::kernel_format(self.head.ty) as i32 }, best, x: sc.x, y: sc.scores });
        (l.stamp)("draft: head");
        self.mul(s, &self.leave, sc.x, sc.next, 1.0, 1);
        (l.stamp)("draft: leave");
        let host = unsafe { &*self.host.add(i) };
        host[0].store(u32::MAX, Release);
        // Just as the model draws, and with the random number it will use there: where the two agree, that is the same word.
        s.launch(k.draw, (1, 1), 256, &Draw { v: sc.scores, best, ids: 0, token: ids + 4, host: host as *const _ as Ptr, n: n as i32, own: 0, inv_temp: if sp.temp > 0.0 { 1.0 / sp.temp } else { 0.0 }, top_p: sp.top_p, u, top_k: sp.top_k });
        (l.stamp)("draft: draw");
        (l.flush)();
    }
    /// Guesses up to `most` tokens after `input`, which stands at `pos`. `likely(i, sure)` says of each guess how likely it and all before it are right.
    /// Returns where the GPU has the token and its guesses, the guesses, and the one that was refused: the next word shows whether it was right.
    /// Without learning from those, a guesser that was wrong for a while would never be asked again.
    pub fn guess(&self, l: &Lent, input: u32, pos: usize, most: usize, sp: &Sampling, us: &[f32], e: Eager, likely: &mut dyn FnMut(usize, f32) -> f32) -> (Ptr, Vec<(u32, f32)>, Option<(u32, f32)>) {
        let most = most.min(MOST).min(us.len());
        l.s.launch(self.k.put, (1, 1), 1, &Put { ids: self.sc.ids, top: self.sc.last, token: input, last: pos as i32 - 1 });
        let (mut out, mut sent, mut on) = (vec![], 0, true);
        for i in 0..most {
            while on && sent < most.min(i + 1 + e.ahead) { self.step(l, sent, pos, sp, us[sent]); sent += 1; }
            if i == sent { break; }
            let host = unsafe { &*self.host.add(i) };
            while host[0].load(Acquire) == u32::MAX { std::hint::spin_loop(); }
            let (token, sure) = (host[0].load(Acquire), f32::from_bits(host[1].load(Acquire)));
            let all = likely(i, sure);
            on &= all >= e.bar;
            if !on && (all < e.ready || i + 1 > e.narrow) { return (self.sc.ids, out, Some((token, sure))); }
            out.push((token, sure));
        }
        (self.sc.ids, out, None)
    }
}
/// The model's layers whose keys the draft model looks at.
pub fn last(layers: usize) -> [usize; 2] { let l = [layers - 2, layers - 1]; debug_assert!(!far(l[0]) && far(l[1])); l }
