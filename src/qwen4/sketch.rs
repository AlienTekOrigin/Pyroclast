// The DFlash 2 draft model of Qwen3.8-Flash-Next (--draft FILE with the architecture "dflash"): its weights, what it remembers, and its
// kernels, see kernels/sketch.h. It lies whole in VRAM, but for two tables with a row per token of which a guess needs 32 rows a
// place; they stay in RAM. engine.rs checks every guess, so nothing here can change the text.
use super::model::VOCAB;
use super::sizes::H;
use crate::gguf::{self, Aligned, Gguf, Value};
use crate::hip::{self, Kernel, Module, Ptr, Stream};
use crate::mem::{self, Vram};
use std::sync::atomic::AtomicUsize;

pub const ROWS: usize = 8; // the last token and 7 blanks
pub const PADDED: usize = 16; // of them as the buffers lie; kernels know this number too
pub const HEADS: usize = 32;
pub const KEYS: usize = 8;
pub const HD: usize = 128;
pub const QKV: usize = (HEADS + 2 * KEYS) * HD;
pub const WIDEN: usize = 3 * H; // the feed-forward's middle
pub const CONV: usize = 4 * H / 16;
pub const RANK: usize = 256;
pub const PICKS: usize = 16;
pub const SPLIT: usize = 8; // of the keys; kernels know this number too
pub const TILE: usize = 256; // rows of a matrix that lie together; kernels know this number too
pub const WINDOW: usize = 2048;
pub const RINGS: usize = WINDOW + 64; // positions kept
pub const TAPS: [usize; 5] = [6, 16, 26, 36, 46]; // it sees what goes into these blocks of the model
pub const MANY: usize = 256; // tokens of a prompt it takes in at once

/// A matrix in 8 bits: bytes, then a factor per 32 of them.
#[derive(Clone, Copy)]
pub struct Mat8 { pub w: Ptr, pub s: Ptr, pub k: usize, pub n: usize }
pub struct Layer { pub norm: Ptr, pub conv: Mat8, pub base: Ptr, pub qkv: Mat8, pub kv: Mat8, pub q_norm: Ptr, pub k_norm: Ptr, pub out: Mat8, pub ffn_norm: Ptr, pub ffn_conv: Mat8, pub ffn_base: Ptr, pub pair: Mat8, pub down: Mat8, /// what it remembers
    pub keys: Ptr, pub values: Ptr }
#[derive(Clone, Copy)]
pub struct Kernels { pub mul: Kernel, pub part: Kernel, pub sum: Kernel, pub tap: Kernel, pub embed: Kernel, pub conv: Kernel, pub turn: Kernel, pub gate: Kernel, pub prep: Kernel, pub attn: Kernel, pub join: Kernel, pub top: Kernel, pub pick: Kernel, pub score: Kernel }
/// Buffers. `taps`: of a pass, `many`: of a prompt; [token][5][H] as f16.
#[derive(Clone, Copy)]
pub struct Room { pub parts: Ptr, pub taps: Ptr, pub many: Ptr, pub h: Ptr, pub xf: Ptr, pub x: Ptr, pub x2: Ptr, pub y: Ptr, pub dyns: Ptr, pub mid: Ptr, pub q: Ptr, pub part: Ptr, pub dots: Ptr, pub att: Ptr, pub logits: Ptr, pub seg: Ptr, pub cand: Ptr, pub unary: Ptr, pub gate: Ptr, pub turns: Ptr }
pub struct Sketch {
    pub layers: Vec<Layer>, pub fc: Mat8, pub seen_norm: Ptr, pub norm: Ptr, pub gate: Mat8, pub k: Kernels, pub r: Room, pub mask: u32,
    pub words: usize, // it only proposes the first ones of the vocabulary, the most common
    pub prev: Ptr, pub prev_s: Ptr, pub next: Ptr, pub next_s: Ptr,
    pub ids: *mut u32, pub best: *mut u32, pub scores: *mut f32, pub flag: *mut u32, // page-locked
    pub seq: AtomicUsize, pub top: AtomicUsize, // guesses made; the end of all positions ever written
    pub vram: usize, pub host: usize,
}
unsafe impl Send for Sketch {}
unsafe impl Sync for Sketch {}

/// Whether a file is such a draft model, not a draft head of the model's own kind.
pub fn is(g: &Gguf) -> bool { matches!(g.meta.get("general.architecture"), Some(Value::Str(s)) if s == b"dflash") }

struct Load<'a> { g: &'a Gguf, v: Vram, s: Stream }
impl Load<'_> {
    fn put<T>(&mut self, to: Ptr, v: &[T]) { self.s.copy_h2d(to, v.as_ptr() as _, std::mem::size_of_val(v)); self.s.sync(); }
    fn floats(&mut self, name: &str, n: usize) -> Result<Ptr, String> {
        let v = self.g.floats(name)?;
        if v.len() != n { return Err(format!("{name}: expected {n} values, found {}", v.len())); }
        let p = self.v.get(n * 4);
        self.put(p, &v);
        Ok(p)
    }
    /// Rows from `0` to `n` of a Q8_0 tensor: the bytes, then the factors as f16.
    fn split(&self, name: &str, k: usize, n: usize, all: usize) -> Result<(Vec<u8>, Vec<u16>), String> {
        let t = self.g.tensor(name)?;
        if t.ty != gguf::Q8_0 || t.dims != [k, all] { return Err(format!("{name}: expected Q8_0 {k} x {all}, found type {} {:?}", t.ty, t.dims)); }
        let mut b = Aligned::new();
        let d = self.g.read(t, 0, n * k, &mut b)?;
        let (mut w, mut s) = (Vec::with_capacity(n * k), Vec::with_capacity(n * k / 32));
        for x in d.chunks_exact(34) { s.push(u16::from_le_bytes([x[0], x[1]])); w.extend_from_slice(&x[2..]); }
        Ok((w, s))
    }
    /// Tensors one under the other, in tiles of 256 rows: 32 columns of all of them, then the next 32. Fetched from many rows instead,
    /// a guess took a third longer.
    fn mat(&mut self, parts: &[(String, usize)], k: usize) -> Result<Mat8, String> {
        let n: usize = parts.iter().map(|p| p.1).sum();
        let whole = n.next_multiple_of(TILE);
        let w = self.v.get(whole * k / 32 * 34);
        let m = Mat8 { w, s: w + (whole * k) as Ptr, k, n };
        let (mut bytes, mut factors, mut at) = (vec![0u8; whole * k], vec![0u16; whole * k / 32], 0);
        for (name, rows) in parts {
            let (b, f) = self.split(name, k, *rows, *rows)?;
            for (i, (x, &f)) in b.chunks_exact(32).zip(&f).enumerate() {
                let (r, c) = (at + i / (k / 32), i % (k / 32));
                let to = (r / TILE * (k / 32) + c) * TILE + r % TILE;
                bytes[to * 32..][..32].copy_from_slice(x);
                factors[to] = f;
            }
            at += rows;
        }
        self.put(m.w, &bytes);
        self.put(m.s, &factors);
        Ok(m)
    }
}

impl Sketch {
    /// `most`: tokens of a pass. The graphics card must be the current one.
    pub fn load(g: &Gguf, most: usize, device: Option<i32>) -> Result<Sketch, String> {
        for (k, want) in [("block_count", 5), ("embedding_length", H), ("feed_forward_length", WIDEN), ("attention.head_count", HEADS), ("attention.head_count_kv", KEYS), ("attention.key_length", HD), ("attention.sliding_window", WINDOW),
            ("block_size", ROWS), ("conv_kernel_size", 2), ("conv_group_size", 16), ("selector_rank", RANK), ("selector_top_k", PICKS)] {
            let found = g.int(&format!("dflash.{k}"));
            if found != Some(want as i64) { return Err(format!("this draft model has {k} = {found:?}; only the DFlash 2 one for Qwen3.8-Flash-Next with {want} is supported")); }
        }
        match g.meta.get("dflash.target_layers") { Some(Value::Ints(t)) if t.iter().map(|&x| x as usize).eq(TAPS) => {} _ => return Err("this draft model looks at other blocks of the model than expected".into()) }
        let base = match g.meta.get("dflash.rope.freq_base") { Some(Value::Float(f)) => *f as f64, _ => 10000.0 };
        let mask = g.int("tokenizer.ggml.mask_token_id").filter(|&m| (0..VOCAB as i64).contains(&m)).ok_or("the draft model names no blank token")? as u32;
        let words = std::env::var("PYROCLAST_DRAFT_WORDS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(65536).clamp(8192, VOCAB / 8192 * 8192) / 8192 * 8192;
        let mut l = Load { g, v: device.map_or_else(Vram::new, Vram::new_on), s: device.map_or_else(Stream::new, Stream::new_on) };
        let mut layers = vec![];
        for i in 0..5 {
            let n = |x: &str| format!("blk.{i}.{x}.weight");
            let qkv = l.mat(&[(n("attn_q"), HEADS * HD), (n("attn_k"), KEYS * HD), (n("attn_v"), KEYS * HD)], H)?;
            let kv = Mat8 { w: qkv.w + (HEADS * HD * H) as Ptr, s: qkv.s + (HEADS * HD * H / 16) as Ptr, n: 2 * KEYS * HD, ..qkv };
            let bytes = RINGS * KEYS * HD * 2;
            layers.push(Layer {
                norm: l.floats(&n("attn_norm"), H)?, conv: l.mat(&[(n("attn_conv_proj"), CONV)], H)?, base: l.floats(&format!("blk.{i}.attn_conv_base"), 4 * H)?, qkv, kv,
                q_norm: l.floats(&n("attn_q_norm"), HD)?, k_norm: l.floats(&n("attn_k_norm"), HD)?, out: l.mat(&[(n("attn_output"), H)], HEADS * HD)?,
                ffn_norm: l.floats(&n("ffn_norm"), H)?, ffn_conv: l.mat(&[(n("ffn_conv_proj"), CONV)], H)?, ffn_base: l.floats(&format!("blk.{i}.ffn_conv_base"), 4 * H)?,
                pair: l.mat(&[(n("ffn_gate"), WIDEN), (n("ffn_up"), WIDEN)], H)?, down: l.mat(&[(n("ffn_down"), H)], WIDEN)?,
                keys: l.v.get(bytes), values: l.v.get(bytes),
            });
        }
        let fc = l.mat(&[("fc.weight".into(), H)], TAPS.len() * H)?;
        let (seen_norm, norm) = (l.floats("enc.output_norm.weight", H)?, l.floats("output_norm.weight", H)?);
        let gate = l.mat(&[("selector_hidden.weight".into(), RANK)], H)?;
        // the tables: the token before may be any, the candidates are among the first ones
        let sizes = [VOCAB * RANK, VOCAB * RANK / 16, words * RANK, words * RANK / 16];
        let host = sizes.iter().sum::<usize>().next_multiple_of(4096);
        let (p, at) = mem::gpu_host(host)?;
        let mut to = 0;
        let mut spots = [0 as Ptr; 4];
        for (i, (name, n)) in [("selector_predecessor.weight", VOCAB), ("selector_successor.weight", words)].into_iter().enumerate() {
            let (w, s) = l.split(name, RANK, n, VOCAB)?;
            for (j, (from, len)) in [(w.as_ptr(), w.len()), (s.as_ptr() as *const u8, s.len() * 2)].into_iter().enumerate() {
                unsafe { std::ptr::copy_nonoverlapping(from, p.add(to), len) };
                spots[i * 2 + j] = at + to as Ptr;
                to += len;
            }
        }
        let turns: Vec<f64> = (0..HD / 2).map(|i| base.powf(-(i as f64) / (HD / 2) as f64) / std::f64::consts::TAU).collect();
        let v = &mut l.v;
        let r = Room {
            parts: v.get(16 << 20), // rows * pieces <= 256 groups of 256 rows, 16 tokens
            taps: v.get(most * TAPS.len() * H * 2), many: v.get(WINDOW * TAPS.len() * H * 2), h: v.get(PADDED * H * 4), xf: v.get(PADDED * H * 4), x: v.get(MANY * H * 2), x2: v.get(PADDED * H * 2), y: v.get(MANY * H * 4), dyns: v.get(PADDED * CONV * 4),
            mid: v.get(PADDED * WIDEN * 2), q: v.get(PADDED * HEADS * HD * 2), part: v.get(SPLIT * HEADS * PADDED * HD * 4), dots: v.get(SPLIT * HEADS * PADDED * 8), att: v.get(PADDED * HEADS * HD * 2),
            logits: v.get(ROWS * words * 4), seg: v.get(ROWS * words / 8192 * PICKS * 8), cand: v.get(ROWS * PICKS * 4), unary: v.get(ROWS * PICKS * 4), gate: v.get(ROWS * RANK * 4), turns: v.get(HD / 2 * 8),
        };
        l.put(r.turns, &turns);
        l.s.zero(r.q, PADDED * HEADS * HD * 2); // the rows behind a block stay zero
        l.s.sync();
        let m = Module::load(hip::gpu().qwen4f())?;
        let k = |n: &str| m.get(n);
        let k = Kernels { mul: k("y_mul"), part: k("y_part"), sum: k("y_sum"), tap: k("y_tap"), embed: k("y_embed"), conv: k("y_conv"), turn: k("y_turn"), gate: k("y_gate"), prep: k("y_prep"), attn: k("y_attn"), join: k("y_join"), top: k("y_top"), pick: k("y_pick"), score: k("y_score") };
        let shared = hip::try_host_alloc(16384, true)?;
        let part = |at: usize| unsafe { shared.add(at) };
        Ok(Sketch { layers, fc, seen_norm, norm, gate, k, r, mask, words, prev: spots[0], prev_s: spots[1], next: spots[2], next_s: spots[3],
            ids: part(0) as _, flag: part(256) as _, best: part(1024) as _, scores: part(4096) as _, seq: AtomicUsize::new(0), top: AtomicUsize::new(0), vram: l.v.total, host })
    }
}
