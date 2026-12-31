// Loading Gemma 4 26B-A4B: the dense weights to VRAM, its 3840 experts to RAM and from there to VRAM. Every matrix may have any of the common
// formats, layer by layer another (src/qwen4/any.rs); nothing is rounded. Dense matrices lie row after row (AnyRows in kernels/any.h).
use super::super::draft::Draft;
use super::super::{far, turns, FAR, NEAR, WINDOW};
use super::kq;
use super::{any, maths};
use crate::gguf::{self, Aligned, Gguf, Value};
use crate::hip::{self, Ptr, Stream};
pub use crate::mem::Vram;
use crate::mem;
use crate::store::Store;
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::sync::Mutex;

pub use super::super::VOCAB;
pub use super::sizes::H;
pub const BLOCKS: usize = 30;
pub const MOE: usize = BLOCKS;
pub const EXPERTS: usize = 128;
pub const XM: usize = super::sizes::M;
pub const HEADS: usize = 16;
/// Heads of keys and values in the layers near, and far.
pub const KVH: [usize; 2] = [8, 2];
/// The middle of the dense feed-forward, and the room it has: see kernels/gmoe.h.
pub const MIDDLE: usize = 2112;
pub const MIDP: usize = 2304;
/// Numbers in the queries, and in the keys or the values, of a layer.
pub const fn sizes_of(far: bool) -> (usize, usize) { if far { (HEADS * FAR, KVH[1] * FAR) } else { (HEADS * NEAR, KVH[0] * NEAR) } }
pub const fn qkv(far: bool) -> usize { let (q, k) = sizes_of(far); q + 2 * k }
/// In how many pieces an expert is read from the SSD: when it is needed at once, and when many are.
const PIECES: [u8; 2] = [3, 3];

/// A dense matrix: `n` rows of `k` numbers.
#[derive(Clone, Copy, Default)]
pub struct Mat { pub w: Ptr, pub k: usize, pub n: usize, pub ty: u32 }
impl Mat { pub fn bytes(&self) -> usize { any::size(self.ty, self.n * self.k) } }
pub struct Block {
    pub norm: Ptr, pub q_norm: Ptr, pub k_norm: Ptr, pub post: Ptr, pub qkv: [Mat; 3], pub out: Mat,
    /// the inputs' weights: dense, experts, router; its matrix; each expert's own factor
    pub enter: [Ptr; 3], pub router: Ptr, pub factors: Ptr,
    pub dense: [Mat; 3], /// the weights of both parts' results, and of their sum
    pub parts: [Ptr; 2], pub ffn_post: Ptr, pub scale: f32,
    /// any::kind of its experts
    pub kind: usize,
}
pub struct Model {
    pub draft: Option<Draft>, /// the class of each layer's experts, and the sizes
    classes: (Vec<u8>, crate::store::Sizes),
    pub blocks: Vec<Block>, pub head: Mat, pub norm: Ptr, pub turns: Ptr,
    pub store: Store,         // the experts in RAM, by layer * 128 + e
    pub source: Option<Gguf>, // the model file, if some of them stay on the SSD
    later: Vec<Job>,          // what loads them
    pub host: usize,          // bytes of RAM the rest takes
    pub ctx: usize, pub vram: usize,
}
unsafe impl Send for Model {}
unsafe impl Sync for Model {}

#[derive(Clone)]
enum Job {
    /// rows of a tensor whose rows have `k` numbers -> rows of a matrix; what it has more of them stays empty
    Rows { name: String, k: usize, from: usize, rows: usize, to: Mat },
    /// matrix `which` (0 gate, 1 up, 2 down) of experts e0..e1 of a layer
    Experts { b: usize, which: usize, e0: usize, e1: usize },
}
/// Where a matrix of an expert is in the file: the tensor, and how many of its rows per expert come before.
fn part(g: &Gguf, b: usize, which: usize) -> (String, usize, usize) {
    let n = |s: &str| format!("blk.{b}.ffn_{s}_exps.weight");
    if which == 2 { return (n("down"), 0, H); }
    if g.tensors.contains_key(&n("gate_up")) { (n("gate_up"), which * XM, 2 * XM) } else { (n(["gate", "up"][which]), 0, XM) }
}
fn matrices(i: usize) -> [(&'static str, usize, usize); 7] {
    let (q, k) = sizes_of(far(i));
    [("attn_q", H, q), ("attn_k", H, k), ("attn_v", H, k), ("attn_output", q, H), ("ffn_gate", H, MIDDLE), ("ffn_up", H, MIDDLE), ("ffn_down", MIDDLE, H)]
}
/// The format a matrix is held in, if the kernels have it: rows that are no multiple of 256 only in formats without anything per 256.
fn held(ty: u32, k: usize) -> Option<u32> { if matches!(ty, gguf::BF16 | gguf::F16) { return Some(ty); } let t = any::own(ty); (any::ALL.contains(&t) && (k % 256 == 0 || any::short(ty))).then_some(t) }

struct Loader<'a> { g: &'a Gguf, jobs: Vec<Job>, v: Vram, s: Stream }
impl Loader<'_> {
    fn dev<T>(&mut self, v: &[T]) -> Ptr {
        let n = std::mem::size_of_val(v);
        let p = self.v.get(n);
        self.s.copy_h2d(p, v.as_ptr() as _, n);
        self.s.sync();
        p
    }
    fn floats(&mut self, name: &str, n: usize) -> Result<Ptr, String> {
        let v = self.g.floats(name)?;
        if v.len() != n { return Err(format!("{name}: expected {n} values, found {}", v.len())); }
        Ok(self.dev(&v))
    }
    fn mat(&mut self, name: &str, k: usize, n: usize) -> Mat {
        let ty = held(self.g.tensors[name].ty, k).expect("`fits` comes first");
        let mut to = Mat { w: 0, k: if k == MIDDLE { MIDP } else { k }, n, ty };
        to.w = self.v.get(to.bytes());
        let step = ((8 << 20) / to.k).next_multiple_of(8);
        for from in (0..n).step_by(step) { self.jobs.push(Job::Rows { name: name.into(), k, from, rows: step.min(n - from), to }); }
        to
    }
}
fn shared(g: &Gguf, name: &str) -> bool { name.ends_with("attn_v.weight") && !g.tensors.contains_key(name) }
/// The formats of a layer's experts.
fn kind(g: &Gguf, b: usize) -> Result<usize, String> {
    let mut t = [0; 3];
    for (which, ty) in t.iter_mut().enumerate() {
        let (name, _, per) = part(g, b, which);
        let x = g.tensor(&name)?;
        let k = if which == 2 { XM } else { H };
        if x.dims != [k, per, EXPERTS] { return Err(format!("{name}: expected [{k}, {per}, {EXPERTS}], found {:?}", x.dims)); }
        *ty = any::own(x.ty);
    }
    let known = |i: usize| t[i] == gguf::BF16 || any::ALL.contains(&t[i]) && (i < 2 || any::short(t[i]));
    ((0..3).all(known) && (t[0] == gguf::BF16) == (t[1] == gguf::BF16)).then_some((t[0] | t[1] << 5 | t[2] << 10) as usize).ok_or_else(|| format!("layer {b}: experts of the types {t:?} are not supported"))
}

impl Model {
    /// Whether this is Gemma 4 26B-A4B, by the numbers in the header.
    pub fn known(g: &Gguf) -> bool { g.int("gemma4.embedding_length") == Some(H as i64) && g.int("gemma4.expert_count") == Some(EXPERTS as i64) }
    /// Whether the file can run: from the header alone.
    pub fn fits(g: &Gguf) -> Result<(), String> {
        for (k, want) in [("block_count", BLOCKS), ("embedding_length", H), ("feed_forward_length", MIDDLE), ("expert_feed_forward_length", XM), ("expert_count", EXPERTS), ("expert_used_count", 8), ("attention.head_count", HEADS), ("attention.key_length", FAR), ("attention.key_length_swa", NEAR), ("attention.sliding_window", WINDOW)] {
            let found = g.int(&format!("gemma4.{k}"));
            if found != Some(want as i64) { return Err(format!("this Gemma has {k} = {found:?}; the 26B-A4B has {want}")); }
        }
        let list = |k: &str| match g.meta.get(&format!("gemma4.attention.{k}")) { Some(Value::Ints(v)) => v.clone(), _ => vec![] };
        if list("sliding_window_pattern").iter().map(|&x| x == 0).ne((0..BLOCKS).map(far)) || list("head_count_kv").iter().map(|&x| x as usize).ne((0..BLOCKS).map(|i| KVH[far(i) as usize])) { return Err("the order of this model's layers is not supported".into()); }
        if ["attention.shared_kv_layers", "embedding_length_per_layer_input"].iter().any(|k| g.int(&format!("gemma4.{k}")).unwrap_or(0) != 0) || g.tensors.contains_key("output.weight") { return Err("this is another kind of Gemma 4 than the 26B-A4B".into()); }
        if !matches!(g.meta.get("gemma4.final_logit_softcapping"), Some(Value::Float(x)) if *x == 30.0) { return Err("this model bends its scores in an unknown way".into()); }
        for (name, k, n) in (0..BLOCKS).flat_map(|i| matrices(i).map(|m| (format!("blk.{i}.{}.weight", m.0), m.1, m.2))).filter(|m| !shared(g, &m.0)).chain([("token_embd.weight".to_string(), H, VOCAB)]) {
            let t = g.tensor(&name)?;
            if t.dims[0] != k || t.count() != k * n { return Err(format!("{name}: expected {k} x {n}, found {:?}", t.dims)); }
            if held(t.ty, k).is_none() { return Err(format!("{name}: numbers of type {} are not supported here", t.ty)); }
        }
        for b in 0..BLOCKS { kind(g, b)?; }
        turns(g, "gemma4").map(|_| ())
    }
    pub fn load(g: &Gguf, draft: Option<&Gguf>, threads: usize) -> Result<Model, String> {
        Model::fits(g)?;
        let mut l = Loader { g, jobs: vec![], v: Vram::new(), s: Stream::new() };
        let mut blocks = vec![];
        for i in 0..BLOCKS {
            let n = |s: &str| format!("blk.{i}.{s}.weight");
            let mut m: Vec<Mat> = vec![];
            for (s, k, rows) in matrices(i) { let x = if shared(g, &n(s)) { m[1] } else { l.mat(&n(s), k, rows) }; m.push(x); }
            for which in 0..3 { for e0 in (0..EXPERTS).step_by(8) { l.jobs.push(Job::Experts { b: i, which, e0, e1: e0 + 8 }); } }
            let d = if far(i) { FAR } else { NEAR };
            let factors = format!("blk.{i}.ffn_down_exps.scale");
            blocks.push(Block {
                norm: l.floats(&n("attn_norm"), H)?, q_norm: l.floats(&n("attn_q_norm"), d)?, k_norm: l.floats(&n("attn_k_norm"), d)?, post: l.floats(&n("post_attention_norm"), H)?,
                qkv: [m[0], m[1], m[2]], out: m[3], enter: [l.floats(&n("ffn_norm"), H)?, l.floats(&n("pre_ffw_norm_2"), H)?, l.floats(&format!("blk.{i}.ffn_gate_inp.scale"), H)?],
                router: l.floats(&n("ffn_gate_inp"), H * EXPERTS)?, factors: if g.tensors.contains_key(&factors) { l.floats(&factors, EXPERTS)? } else { l.dev(&[1f32; EXPERTS]) },
                dense: [m[4], m[5], m[6]], parts: [l.floats(&n("post_ffw_norm_1"), H)?, l.floats(&n("post_ffw_norm_2"), H)?], ffn_post: l.floats(&n("post_ffw_norm"), H)?,
                scale: if g.tensors.contains_key(&n("layer_output_scale")) { g.floats(&n("layer_output_scale"))?[0] } else { 1.0 }, kind: kind(g, i)?,
            });
        }
        let (head, norm) = (l.mat("token_embd.weight", H, VOCAB), l.floats("output_norm.weight", H)?);
        let turns = l.dev(&turns(g, "gemma4")?);
        let draft = draft.map(|d| Draft::load(d, H, HEADS, threads)).transpose()?;
        let more = draft.as_ref().map_or(0, |d| d.vram);
        let (later, now) = std::mem::take(&mut l.jobs).into_iter().partition(|j| matches!(j, Job::Experts { .. }));
        run_all(g, now, threads, &Store::none(), &[], false)?;
        let bytes: Vec<usize> = blocks.iter().map(|b| any::used(b.kind)).collect();
        let largest = *bytes.iter().max().unwrap();
        // files whose layers have experts of much different sizes get places in classes
        let classes = if bytes.iter().all(|&b| b * 10 > largest * 9) { (vec![0; BLOCKS], crate::store::Sizes::one(largest.next_multiple_of(4096))) } else { crate::store::Sizes::of(&bytes) };
        Ok(Model { draft, classes, blocks, head, norm, turns, store: Store::none(), source: None, later, host: 0, ctx: g.int("gemma4.context_length").unwrap_or(VOCAB as i64) as usize, vram: l.v.total + more })
    }
    /// Loads the experts into `places` places in RAM; the ones with an address in `direct` end up there, in VRAM, and only there.
    /// Those in `skip` stay on the SSD.
    pub fn load_experts(&mut self, g: &Gguf, threads: usize, (sizes, places): (crate::store::Sizes, usize), direct: Vec<Ptr>, skip: &[bool]) -> Result<(), String> {
        let (t, all) = (std::time::Instant::now(), direct.len());
        let class = (0..all).map(|e| self.class(e)).collect();
        let group = sizes.group() * if places < all { 1 } else { 8 };
        self.store = Store::sized(sizes, class, places, group, 3, direct, skip.contains(&true))?;
        mem::told(self.store.sizes.at(self.store.locked), self.store.places - self.store.locked, t);
        let mut jobs = std::mem::take(&mut self.later);
        if self.store.on_ssd {
            self.source = Some(g.twin()?);
            self.store.pieces = PIECES;
        }
        // in small portions if RAM is short, and only what does not stay on the SSD
        if places < all {
            let n = if self.store.on_ssd { 1 } else { self.store.sizes.at_once(threads) };
            jobs = jobs.into_iter().flat_map(|j| match j {
                Job::Experts { b, which, e0, e1 } => (e0..e1).step_by(n).filter(|e| !skip[b * EXPERTS + e]).map(|e| Job::Experts { b, which, e0: e, e1: (e + n).min(e1) }).collect(),
                j => vec![j],
            }).collect();
        }
        run_all(g, jobs, threads, &self.store, &self.blocks.iter().map(|b| b.kind).collect::<Vec<_>>(), places < all)
    }
    /// Loads part `which` of expert `id` into its place in RAM, by itself: one of its three matrices.
    pub fn load_part(&self, g: &Gguf, id: usize, which: usize, buf: &mut Aligned, s: &Stream) -> Result<(), String> {
        let (b, e) = (id / EXPERTS, id % EXPERTS);
        expert(g, b, which % 3, e, e + 1, self.blocks[b].kind, buf, &self.store, std::ptr::null_mut(), s)
    }
    pub fn all(&self) -> usize { MOE * EXPERTS }
    /// SSD experts are not repacked into a sidecar cache for this model.
    pub fn repacks(&self) -> bool { false }
    pub fn moe_blocks(&self) -> Vec<usize> { (0..BLOCKS).collect() }
    pub fn code(&self) -> &'static [u8] { hip::gpu().gemmax() }
    pub fn places(&self) -> crate::store::Sizes { self.classes.1.clone() }
    /// Room for any expert.
    pub fn slot(&self) -> usize { self.classes.1.large() }
    /// What a number in the GPU's table counts.
    pub fn step(&self) -> usize { if self.classes.1.classes() == 1 { self.slot() } else { 4096 } }
    pub fn class(&self, id: usize) -> u8 { self.classes.0[id / EXPERTS] }
    pub fn size(&self, id: usize) -> usize { any::used(self.blocks[id / EXPERTS].kind) }
    /// See `Lists`: the kernels need no expert's number.
    pub fn mark(&self) -> u32 { 0 }
    /// Whether most experts are in 4 or 5 bits.
    fn light(&self) -> bool { any::used(self.blocks[0].kind) * 4 < any::N * 9 }
    /// In how many pieces the second matrices of a layer's experts are calculated while writing.
    pub fn pieces(&self, _: usize) -> usize { super::maths::PIECES }
    pub fn cost(&self) -> (f64, f64) { if self.light() { super::sizes::COST4 } else { kq::COST } }
    pub fn usual() -> Option<Vec<f32>> { None }
    pub fn timed(&self) -> Option<(f64, f64)> { Some(if self.light() { super::sizes::TIMED4 } else { kq::TIMED }) }
    pub fn weights(&self, id: usize) -> maths::E { maths::E::new(self.expert(id), maths::ANY + self.blocks[id / EXPERTS].kind) }
    pub fn expert(&self, id: usize) -> *const u8 { self.store.at(id) }
}

/// Runs the jobs in file order, so the drive sees long sequential runs. `together`: expert by expert, if they need a place only until they are whole.
fn run_all(g: &Gguf, mut jobs: Vec<Job>, threads: usize, store: &Store, kinds: &[usize], together: bool) -> Result<(), String> {
    if together { jobs.sort_by_key(|j| if let Job::Experts { b, which, e0, .. } = j { (*b, *e0, *which) } else { (0, 0, 0) }); }
    else { jobs.sort_by_cached_key(|j| { let (n, f) = match j { Job::Rows { name, from, .. } => (name.clone(), *from), Job::Experts { b, which, e0, .. } => (part(g, *b, *which).0, *e0) }; let t = &g.tensors[&n]; (t.file, t.off, f) }); }
    let (next, err) = (AtomicUsize::new(0), Mutex::new(None));
    std::thread::scope(|sc| for _ in 0..threads {
        sc.spawn(|| {
            hip::bind_thread();
            let (s, stage, mut buf) = (Stream::new(), hip::host_alloc(STAGE, false), Aligned::new());
            while let Some(j) = jobs.get(next.fetch_add(1, Relaxed)) {
                let r = match j {
                    Job::Rows { name, k, from, rows, to } => dense(g, name, *k, *from, *rows, to, &mut buf, stage, &s),
                    Job::Experts { b, which, e0, e1 } => expert(g, *b, *which, *e0, *e1, kinds[*b], &mut buf, store, stage, &s),
                };
                if let Err(e) = r { *err.lock().unwrap() = Some(e); break; }
            }
            s.sync();
            hip::host_free(stage);
        });
    });
    match err.into_inner().unwrap() { Some(e) => Err(e), None => Ok(()) }
}
const STAGE: usize = 24 << 20;

#[allow(clippy::too_many_arguments)]
fn dense(g: &Gguf, name: &str, k: usize, from: usize, rows: usize, to: &Mat, buf: &mut Aligned, stage: *mut u8, s: &Stream) -> Result<(), String> {
    let t = g.tensor(name)?;
    let d = g.read(t, from * k, rows * k, buf)?;
    let (row, whole) = (t.bytes_of(k), t.bytes_of(to.k));
    let (part, all, first) = (rows * to.k, to.n * to.k, from * to.k);
    if matches!(to.ty, gguf::BF16 | gguf::F16) {
        unsafe { std::ptr::write_bytes(stage, 0, part * 2); for r in 0..rows { std::ptr::copy_nonoverlapping(d[r * row..].as_ptr(), stage.add(r * whole), row); } }
        s.copy_h2d(to.w + (first * 2) as Ptr, stage, part * 2);
    } else {
        // what is empty has a scale of zero
        let at = kq::parts_in(to.ty, stage, part);
        let (mut line, each) = (vec![0u8; whole], t.bytes_of(256));
        for r in 0..rows {
            line[..row].copy_from_slice(&d[r * row..(r + 1) * row]);
            for (i, b) in line.chunks_exact(each).enumerate() { let q = r * (to.k / 256) + i; unsafe { kq::store(to.ty, &kq::read(t.ty, b), at, q, |c| q * 8 + c) }; }
        }
        let ends = |n: usize| [0, kq::sc_at(n), kq::sup_at(n), kq::ext_of(to.ty, n), kq::size(to.ty, n)];
        let (a, b) = (ends(part), ends(all));
        for i in 0..4 { let n = a[i + 1] - a[i]; if n > 0 { s.copy_h2d(to.w + (b[i] + (b[i + 1] - b[i]) / to.n * from) as Ptr, at[i], n); } }
    }
    s.sync();
    Ok(())
}
#[allow(clippy::too_many_arguments)]
fn expert(g: &Gguf, b: usize, which: usize, e0: usize, e1: usize, kind: usize, buf: &mut Aligned, store: &Store, stage: *mut u8, s: &Stream) -> Result<(), String> {
    let (name, skip, per) = part(g, b, which);
    let (t, k, ty) = (g.tensor(&name)?, if which == 2 { XM } else { H }, any::types(kind)[which]);
    let each = t.bytes_of(256);
    // experts lie one after the other, each with `per` rows: gate and up in one tensor
    let d = g.read(t, (e0 * per + skip) * k, ((e1 - e0 - 1) * per + any::N / k) * k, buf)?;
    for e in e0..e1 {
        let id = b * EXPERTS + e;
        if ty == gguf::BF16 {
            let to = unsafe { store.load_to(id).add(any::at(kind, which)) };
            for (i, x) in d[(e - e0) * per * k * 2..][..any::N * 2].chunks_exact(64).enumerate() { unsafe { std::ptr::copy_nonoverlapping(x.as_ptr(), to.add(any::seat(which, i * 32) * 64), 64) }; }
            store.loaded(id, any::used(kind), stage, s);
            continue;
        }
        let to = any::parts_of(store.load_to(id), kind, which);
        for (i, x) in d[t.bytes_of((e - e0) * per * k)..][..t.bytes_of(any::N)].chunks_exact(each).enumerate() { let at = any::seats(which, i * 256); unsafe { kq::store(ty, &kq::read(t.ty, x), to, i, |c| at[c]) }; }
        store.loaded(id, any::used(kind), stage, s);
    }
    Ok(())
}
