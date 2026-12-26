// Loading NemoChonk: dense weights to VRAM, all 14336 experts to page-locked RAM, and the plan of the 40 blocks.
use super::experts::{pack2, put, Kind, E, N, PIECES, SLOT, W_NIB, W_SCL};
use crate::gguf::{self, f32_to_f16, Aligned, Gguf};
use crate::hip::{self, Ptr, Stream};
pub use crate::mem::Vram;
use crate::mem::{self, gpu_host};
use crate::muse::mixed;
use crate::store::{Sizes, Store};
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::sync::Mutex;

pub const BLOCKS: usize = 40;
pub const H: usize = 3072;
pub const VOCAB: usize = 262144;
pub const EXPERTS: usize = 512;
pub const MOE: usize = 28;
pub const DSA: [usize; 8] = [3, 7, 12, 17, 22, 27, 32, 36];
const NO_FFN: [usize; 8] = [2, 6, 11, 16, 21, 26, 31, 35];
const DENSE: [usize; 4] = [0, 1, 38, 39];
pub const GDIM: usize = 18528;
/// For every expert, layer by layer: 255 times the root of the share of words that choose it, counted in 50 answers about many things in
/// twelve languages. So that the busy ones are in VRAM before the first word.
static USAGE: &[u8; MOE * EXPERTS] = include_bytes!("usage.bin");
/// The keep16 cut: some quants (unsloth's) keep tensors this small at F32; mat() converts them instead of refusing.
const KEEP16: usize = 65_536;

/// A matrix in VRAM. Q8: int8 [n][k], then one f16 scale per 32 columns. Or up to five parts one under the other, each in the format of the
/// file, row after row: see kernels/formats.h and muse/mixed.rs.
#[derive(Clone, Copy, Default)]
pub struct Mat { pub w: Ptr, pub s: Ptr, pub k: usize, pub n: usize, pub parts: Parts }
/// Rows of one format; `fmt` 0 in the first: all is Q8.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct MixPart { pub w: Ptr, pub rows: i32, pub fmt: i32 }
pub type Parts = [MixPart; 5];
impl Mat {
    pub fn mixed(&self) -> bool { self.parts[0].fmt != 0 }
    pub fn bytes(&self) -> usize { if self.mixed() { self.parts.iter().filter(|p| p.fmt != 0).map(|p| mixed::size(p.fmt as u32, p.rows as usize * self.k)).sum() } else { self.n * self.k / 32 * 34 } }
}

/// A normalized read of the three residual streams.
#[derive(Clone, Copy, Default)]
pub struct ReadOp { pub r: [f32; 3], pub norm: Ptr }
/// An update of the three residual streams.
#[derive(Clone, Copy, Default)]
pub struct WriteOp { pub wr: [f32; 3], pub rt: [f32; 3] }

#[derive(Clone, Copy, Default)]
pub struct Gdp { pub proj: Mat, pub out: Mat, pub conv: Ptr, pub a: Ptr, pub dt: Ptr, pub norm: Ptr }
#[derive(Clone, Copy, Default)]
pub struct Attn { pub layer: usize, pub proj: Mat, pub qb: Mat, pub out: Mat, pub kw: Ptr, pub kb: Ptr, pub qw: Ptr, pub qb_b: Ptr }
#[derive(Clone, Copy, Default)]
pub struct Moe { pub mi: usize, pub gate: Ptr, pub bias: Ptr, pub down: Mat, pub up: Mat, pub s1: Mat, pub s2: Mat, pub norm: Ptr, pub read: ReadOp }

pub enum Mixer { Gdp(Gdp), Attn(Attn) }
pub enum Ffn { None, Dense(Mat, Mat), Moe(Moe) }
pub struct Block { pub mixer: Mixer, pub ffn: Ffn, pub aread: ReadOp, pub awrite: WriteOp, pub fread: ReadOp, pub fwrite: WriteOp }

/// The draft head ("MTP"): one more attention + MoE block that guesses the next token from the model's last hidden state.
pub struct Draft { pub e_norm: Ptr, pub h_norm: Ptr, pub join: Mat, pub attn_norm: Ptr, pub attn: Attn, pub ffn_norm: Ptr, pub moe: Moe, pub norm: Ptr,
    /// On cards with room for it: weights and scales of the output head's first `FEW` rows in MXFP4. Only for guesses, which the model checks: half the bits, twice
    /// the tokens in the same time.
    pub few: Option<(Ptr, Ptr)> }
/// Rows of the output head that the draft head looks at: the most common tokens. With 32,768 in 8 bits 52 guesses in 100 were right, with these 57.
pub const FEW: usize = 131072;
/// On smaller cards the draft head looks at so many rows of the output head itself. There the copy's 214 MB are worth more as places for
/// experts: with 16 GB (simulated) it wrote 142 instead of 146 tok/s.
pub const SHORT: usize = 32768;

pub struct Model {
    pub draft: Option<Draft>,
    pub blocks: Vec<Block>,
    pub head: Mat,
    pub head_read: ReadOp,
    pub store: Store,         // the experts in RAM, by mi * 512 + e
    names: Vec<String>,       // of the experts' tensors, by block and part: for those that stay on the SSD
    pub source: Option<Gguf>, // the model file, if there are any
    later: [Vec<Job>; 2],     // what loads them, for the model and for the draft head
    pub kinds: Vec<Kind>,     // the formats of each layer's experts, the draft head's last
    pub iq: bool,             // some are i-quants: other kernels, and places of several sizes
    classes: (Vec<u8>, Sizes),
    pub host: usize,          // bytes of RAM the rest takes
    pub embed_dev: Ptr,       // page-locked Q8_0 rows, 96 x 34 bytes each, as the GPU addresses them
    pub eps: f32,
    pub ctx: usize,
    pub vram: usize,
}
unsafe impl Send for Model {}
unsafe impl Sync for Model {}

enum Job {
    /// rows of a Q8_0 tensor -> rows of a device matrix
    Q8 { name: String, from: usize, rows: usize, to: Mat, at: usize },
    /// rows of a tensor in a format of few bits, as they are -> rows of a part of a matrix
    Mix { name: String, from: usize, rows: usize, k: usize, to: MixPart },
    /// experts e0..e1 of one layer; which = 0 for W1, 1 for W2
    Experts { name: String, mi: usize, e0: usize, e1: usize, which: usize },
    Embed { from: usize, rows: usize },
}

/// `iq`: for the kernels that read i-quants.
struct Loader<'a> { g: &'a Gguf, jobs: Vec<Job>, v: Vram, s: Stream, iq: bool }
impl Loader<'_> {
    fn dev(&mut self, bytes: &[u8]) -> Ptr {
        let p = self.v.get(bytes.len());
        self.s.copy_h2d(p, bytes.as_ptr(), bytes.len());
        self.s.sync();
        p
    }
    fn floats(&mut self, name: &str) -> Result<Ptr, String> {
        let v = self.g.floats(name)?;
        Ok(self.dev(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }))
    }
    /// The same as `mat` for the matrices that the kernels read in the formats of the file: parts in few bits stay as they are.
    fn any(&mut self, names: &[(String, usize)], k: usize) -> Result<Mat, String> {
        let few = |g: &Gguf, name: &str| g.tensor(name).is_ok_and(|t| kept(t.ty));
        if !self.iq || !names.iter().any(|x| few(self.g, &x.0)) { return self.mat(names, k); }
        let (mut parts, mut n, mut at) = (Parts::default(), 0, 0);
        while at < names.len() {
            if n == parts.len() { return Err(format!("{}: more formats than one matrix can have", names[at].0)); }
            let (name, rows) = &names[at];
            if few(self.g, name) {
                let t = self.g.tensor(name)?;
                if t.dims[0] != k || t.count() != k * rows || rows % 128 != 0 { return Err(format!("{name}: expected {k} x {rows}, found {:?}", t.dims)); }
                let p = MixPart { w: self.v.get(mixed::size(t.ty, k * rows)), rows: *rows as i32, fmt: mixed::kernel_format(t.ty) as i32 };
                let step = (8 << 20) / k;
                for from in (0..*rows).step_by(step) { self.jobs.push(Job::Mix { name: name.clone(), from, rows: step.min(rows - from), k, to: p }); }
                parts[n] = p;
                at += 1;
            } else {                                       // neighbours in 8 bits are one part
                let end = (at..names.len()).find(|&i| few(self.g, &names[i].0)).unwrap_or(names.len());
                let m = self.mat(&names[at..end], k)?;
                if m.n % 128 != 0 && end < names.len() { return Err(format!("{name}: {} rows in 8 bits before others", m.n)); }
                parts[n] = MixPart { w: m.w, rows: m.n as i32, fmt: gguf::Q8_0 as i32 };
                at = end;
            }
            n += 1;
        }
        Ok(Mat { w: parts[0].w, s: 0, k, n: names.iter().map(|x| x.1).sum(), parts })
    }
    /// Stacks Q8_0 tensors with the same number of columns into one matrix.
    /// Tensors the file keeps at BF16/F16, in 2 to 4 bits, or at F32 and no bigger than KEEP16, convert here, so every row of a Mat is Q8_0 however it shipped.
    fn mat(&mut self, names: &[(String, usize)], k: usize) -> Result<Mat, String> {
        let n: usize = names.iter().map(|x| x.1).sum();
        let w = self.v.get(n * k / 32 * 34);
        let m = Mat { w, s: w + (n * k) as Ptr, k, n, ..Mat::default() };
        let mut at = 0;
        for (name, rows) in names {
            if name.is_empty() { at += rows; continue; } // unused rows that only keep the layout
            let t = self.g.tensor(name)?;
            // The official MXFP4 file keeps its dense weights at BF16; other files may use F16 or F32.
            // Small F32 tensors convert synchronously here. BF16/F16 can far exceed KEEP16, so they convert in chunks via Job::Q8 (see run()).
            let convert = t.ty == gguf::F32 && t.count() <= KEEP16;
            let chunked = t.ty == gguf::Q8_0 || t.ty == gguf::BF16 || t.ty == gguf::F16 || few_bits(t.ty) && k % 256 == 0;
            if t.dims[0] != k || t.count() != k * rows || (!convert && !chunked) {
                return Err(format!("{name}: expected Q8_0, BF16, F16, an i-quant or a K format (F32 up to KEEP16) {k} x {rows}, found type {} {:?}", t.ty, t.dims));
            }
            if convert {
                let x = self.g.floats(name)?;
                let (q, d) = q8_0(&x);
                self.s.copy_h2d(m.w + (at * k) as Ptr, q.as_ptr(), q.len());
                self.s.copy_h2d(m.s + (at * k / 32 * 2) as Ptr, d.as_ptr(), d.len());
                self.s.sync();
            } else {
                let step = (8 << 20) / k;
                for from in (0..*rows).step_by(step) {
                    self.jobs.push(Job::Q8 { name: name.clone(), from, rows: step.min(rows - from), to: m, at: at + from });
                }
            }
            at += rows;
        }
        Ok(m)
    }
    fn attn(&mut self, b: usize, layer: usize) -> Result<Attn, String> {
        let n = |s: &str| format!("blk.{b}.{s}.weight");
        let proj = self.mat(&[(n("attn_q"), 4096), (n("attn_k"), 256), (n("attn_v"), 256), (n("indexer.attn_k"), 128), (if b < BLOCKS { n("indexer.proj") } else { String::new() }, 4)], H)?;
        Ok(Attn {
            layer, proj, qb: self.mat(&[(n("indexer.attn_q_b"), 512)], H)?, out: self.mat(&[(n("attn_output"), H)], 4096)?,
            kw: self.floats(&n("indexer.k_norm"))?, kb: self.floats(&format!("blk.{b}.indexer.k_norm.bias"))?,
            qw: self.floats(&n("indexer.q_norm"))?, qb_b: self.floats(&format!("blk.{b}.indexer.q_norm.bias"))?,
        })
    }
    fn moe(&mut self, b: usize, mi: usize, streams: bool) -> Result<Moe, String> {
        let n = |s: &str| format!("blk.{b}.{s}.weight");
        // gate = hi + lo / 4096 with both halves f16: the FP32 router weights to ~23 bits, usable by the matrix units
        let gate = self.g.floats(&n("ffn_gate_inp"))?;
        let mut hl = vec![0u16; gate.len() * 2];
        for (i, &w) in gate.iter().enumerate() {
            hl[i] = f32_to_f16(w);
            hl[gate.len() + i] = f32_to_f16((w - gguf::f16_to_f32(hl[i])) * 4096.0);
        }
        let gate = self.dev(unsafe { std::slice::from_raw_parts(hl.as_ptr() as *const u8, hl.len() * 2) });
        let bias = if self.g.tensors.contains_key(&n("exp_probs_b")) { n("exp_probs_b") } else { format!("blk.{b}.exp_probs_b.bias") };
        let read = if streams { self.read(&n("hc_moe_read"), &n("ffn_pre_exp_norm"))? } else { ReadOp { r: [0.0; 3], norm: self.floats(&n("ffn_pre_exp_norm"))? } };
        Ok(Moe {
            mi, gate, bias: self.floats(&bias)?, down: self.mat(&[(n("ffn_latent_down"), 768)], H)?, up: self.mat(&[(n("ffn_latent_up"), H)], 768)?,
            s1: self.any(&[(n("ffn_up_shexp"), 4096)], H)?, s2: self.any(&[(n("ffn_down_shexp"), H)], 4096)?,
            norm: self.floats(&n("ffn_routed_norm"))?, read,
        })
    }
    fn experts(&mut self, b: usize, mi: usize) -> Result<Kind, String> {
        let ty = |t: &str| self.g.tensor(&format!("blk.{b}.{t}.weight")).map(|t| t.ty);
        let (up, down) = (ty("ffn_up_exps")?, ty("ffn_down_exps")?);
        let kind = Kind::of(up, down).ok_or_else(|| format!("blk.{b}: experts of types {up} and {down} are not supported: only MXFP4, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S"))?;
        for (which, t) in ["ffn_up_exps", "ffn_down_exps"].iter().enumerate() {
            let name = format!("blk.{b}.{t}.weight");
            let x = self.g.tensor(&name)?;
            let (k, n) = [(768, 4096), (4096, 768)][which];
            if x.dims[..3.min(x.dims.len())] != [k, n, EXPERTS] || x.count() != N * EXPERTS { return Err(format!("{name}: expected {EXPERTS} experts of {k} x {n}, found {:?}", x.dims)); }
            for e0 in (0..EXPERTS).step_by(8) { self.jobs.push(Job::Experts { name: name.clone(), mi, e0, e1: e0 + 8, which }); }
        }
        Ok(kind)
    }
    /// Reads everything that was planned but the experts, whose jobs it returns.
    fn run(&mut self, threads: usize, embed: *mut u8) -> Result<Vec<Job>, String> {
        let (later, now) = std::mem::take(&mut self.jobs).into_iter().partition(|j| matches!(j, Job::Experts { .. }));
        run_all(self.g, now, threads, &Store::none(), &[], embed, false)?;
        Ok(later)
    }
    fn vec3(&self, name: &str) -> Result<[f32; 3], String> { self.g.floats(name)?.try_into().map_err(|_| format!("{name}: expected 3 values")) }
    fn read(&mut self, r: &str, norm: &str) -> Result<ReadOp, String> { Ok(ReadOp { r: self.vec3(r)?, norm: self.floats(norm)? }) }
    fn write(&self, p: &str) -> Result<WriteOp, String> {
        let m = self.g.floats(&format!("{p}_mix.weight"))?;
        Ok(WriteOp { wr: self.vec3(&format!("{p}_write.weight"))?, rt: [m[0], m[4], m[8]] })
    }
}

/// Runs the jobs in file order, so the drive sees long sequential runs.
fn run_all(g: &Gguf, mut jobs: Vec<Job>, threads: usize, store: &Store, kinds: &[Kind], embed: *mut u8, together: bool) -> Result<(), String> {
    let key = |j: &Job| { let (n, f) = match j { Job::Q8 { name, from, .. } | Job::Mix { name, from, .. } => (name.as_str(), from * 1000), Job::Experts { name, e0, .. } => (name.as_str(), *e0), Job::Embed { from, .. } => ("token_embd.weight", *from) }; let t = g.tensor(n).unwrap(); (t.file, t.off, f) };
    // expert by expert if they need a place only until they are whole
    if together { jobs.sort_by_key(|j| if let Job::Experts { mi, e0, which, .. } = j { (*mi, *e0, *which) } else { (0, 0, 0) }); } else { jobs.sort_by_key(key); }
    let next = AtomicUsize::new(0);
    let err: Mutex<Option<String>> = Mutex::new(None);
    let em = embed as usize;
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| {
                hip::bind_thread();
                let s = Stream::new();
                let stage = hip::host_alloc(9 << 20, false);
                let mut buf = Aligned::new();
                while let Some(j) = jobs.get(next.fetch_add(1, Relaxed)) {
                    if let Err(e) = run(g, j, &mut buf, stage, &s, store, kinds, em as *mut u8) { *err.lock().unwrap() = Some(e); break; }
                }
                s.sync();
                hip::host_free(stage);
            });
        }
    });
    match err.into_inner().unwrap() { Some(e) => Err(e), None => Ok(()) }
}

impl Model {
    /// `roomy`: the card has room for `Draft::few`.
    pub fn load(g: &Gguf, draft: Option<&Gguf>, threads: usize, roomy: bool) -> Result<Model, String> {
        match g.meta.get("general.architecture") {
            Some(gguf::Value::Str(s)) if s == b"nemochonk" => {}
            a => return Err(format!("Pyroclast only runs the nemochonk architecture, this file is {a:?}")),
        }
        for (k, want) in [("embedding_length", H), ("expert_count", EXPERTS), ("expert_used_count", 10)] {
            if g.int(&format!("nemochonk.{k}")).is_some_and(|v| v as usize != want) { return Err(format!("nemochonk.{k} is not {want}: only NemoChonk Nano 95B is supported")); }
        }
        // block_count is BLOCKS, or BLOCKS+1 when the file carries its own MTP block at blk.40
        if let Some(v) = g.int("nemochonk.block_count") {
            if v != BLOCKS as i64 && v != BLOCKS as i64 + 1 { return Err(format!("nemochonk.block_count is not {BLOCKS} or {BLOCKS}+1 (built-in MTP block): only NemoChonk Nano 95B is supported")); }
        }
        let iq = g.tensors.values().any(|t| t.name.ends_with("_exps.weight") && t.ty != gguf::MXFP4);
        let mut l = Loader { g, jobs: vec![], v: Vram::new(), s: Stream::new(), iq };
        let (mut blocks, mut kinds) = (vec![], vec![]);
        let (mut mi, mut ai) = (0, 0);
        for b in 0..BLOCKS {
            let n = |s: &str| format!("blk.{b}.{s}.weight");
            let aread = l.read(&n("hc_attn_read"), &n("attn_norm"))?;
            let awrite = l.write(&format!("blk.{b}.hc_attn"))?;
            let mixer = if DSA.contains(&b) {
                let a = l.attn(b, ai)?;
                ai += 1;
                Mixer::Attn(a)
            } else {
                let proj = l.any(&[(n("attn_q"), 3072), (n("attn_k"), 9216), (n("attn_v"), 4608), (n("attn_gate"), 1536), (n("ssm_alpha"), 24), (n("ssm_beta"), 72)], H)?;
                let ssm_a = if g.tensors.contains_key(&n("ssm_a")) { n("ssm_a") } else { format!("blk.{b}.ssm_a") };
                Mixer::Gdp(Gdp {
                    proj, out: l.any(&[(n("attn_output"), H)], 1536)?, conv: l.floats(&n("ssm_conv1d"))?, a: l.floats(&ssm_a)?,
                    dt: l.floats(&format!("blk.{b}.ssm_dt.bias"))?, norm: l.floats(&n("ssm_norm"))?,
                })
            };
            if NO_FFN.contains(&b) {
                blocks.push(Block { mixer, ffn: Ffn::None, aread, awrite, fread: aread, fwrite: awrite });
                continue;
            }
            let fread = l.read(&n("hc_ffn_read"), &n("ffn_norm"))?;
            let fwrite = l.write(&format!("blk.{b}.hc_ffn"))?;
            let ffn = if DENSE.contains(&b) {
                Ffn::Dense(l.mat(&[(n("ffn_up"), 12288)], H)?, l.mat(&[(n("ffn_down"), H)], 12288)?)
            } else {
                let m = l.moe(b, mi, true)?;
                kinds.push(l.experts(b, mi)?);
                mi += 1;
                Ffn::Moe(m)
            };
            blocks.push(Block { mixer, ffn, aread, awrite, fread, fwrite });
        }
        let head = l.any(&[("output.weight".into(), VOCAB)], H)?;
        let head_read = l.read("hc_head_read.weight", "output_norm.weight")?;
        let t = g.tensor("token_embd.weight")?;
        if t.dims[0] != H || t.count() != VOCAB * H || ![gguf::Q8_0, gguf::BF16, gguf::F16, gguf::F32].contains(&t.ty) {
            return Err(format!("token_embd.weight: expected Q8_0, BF16, F16 or F32 {H} x {VOCAB}, found type {} {:?}", t.ty, t.dims));
        }
        for from in (0..VOCAB).step_by(4096) { l.jobs.push(Job::Embed { from, rows: 4096 }); }

        let t = std::time::Instant::now();
        let host = VOCAB * 96 * 34;
        let (embed, embed_dev) = gpu_host(host)?;
        mem::told(host, 0, t);
        let mut later = [l.run(threads, embed)?, vec![]];
        let mut vram = l.v.total;
        let draft = match draft { None => None, Some(dg) => { let file = g; let (mut d, n, jobs, kind) = Draft::load(dg, threads, iq)?; vram += n; later[1] = jobs; kinds.push(kind); if roomy { d.few = Some(few(&l.s, &head, file, threads, &mut vram)?); } Some(d) } };
        let eps = match g.meta.get("nemochonk.attention.layer_norm_rms_epsilon") { Some(gguf::Value::Float(f)) => *f as f32, _ => 1e-5 };
        let ctx = g.int("nemochonk.context_length").unwrap_or(1 << 20) as usize;
        // MXFP4 for prompts and i-quants of a draft head are in one set of kernels each
        if kinds[..MOE].iter().any(|k| k.mx() == iq) || !iq && kinds.iter().any(|k| !k.mx()) { return Err("experts in MXFP4 in some layers and in i-quants in others are not supported".into()); }
        let classes = if iq { classes(&kinds) } else { (vec![0; kinds.len()], Sizes::one(SLOT)) };
        Ok(Model { kinds, iq, classes, draft, blocks, head, head_read, embed_dev, store: Store::none(), names: vec![], source: None, later, host, eps, ctx, vram })
    }
    /// Loads the experts into `places` places in RAM; the ones with an address in `direct` end up there, in VRAM, and only there.
    /// Those in `skip` stay on the SSD.
    pub fn load_experts(&mut self, g: &Gguf, draft: Option<&Gguf>, threads: usize, places: usize, direct: Vec<Ptr>, skip: &[bool]) -> Result<(), String> {
        let (t, all) = (std::time::Instant::now(), direct.len());
        let (sizes, class) = (self.places(), (0..all).map(|e| self.class(e)).collect());
        let group = if places < all { sizes.group() } else if self.iq { sizes.group() * 8 } else { EXPERTS };
        self.store = Store::sized(sizes, class, places, group, 2, direct, skip.contains(&true))?;
        mem::told(self.store.sizes.at(self.store.locked), self.store.places - self.store.locked, t);
        let [mut main, more] = std::mem::take(&mut self.later);
        if self.store.on_ssd {
            self.source = Some(g.twin()?);
            self.store.pieces = [6, 2];
            self.names = vec![String::new(); MOE * 2];
            for j in &main { if let Job::Experts { name, mi, which, .. } = j { self.names[mi * 2 + which] = name.clone(); } }
            main = main.into_iter().flat_map(|j| match j {
                Job::Experts { name, mi, e0, e1, which } => (e0..e1).filter(|e| !skip[mi * EXPERTS + e]).map(|e| Job::Experts { name: name.clone(), mi, e0: e, e1: e + 1, which }).collect(),
                j => vec![j],
            }).collect();
        }
        run_all(g, main, threads, &self.store, &self.kinds, std::ptr::null_mut(), places < all)?;
        if let Some(g) = draft { run_all(g, more, threads, &self.store, &self.kinds, std::ptr::null_mut(), places < all)?; }
        Ok(())
    }
    /// Loads part `which` of expert `id` into its place in RAM, by itself.
    pub fn load_part(&self, g: &Gguf, id: usize, which: usize, buf: &mut Aligned, s: &Stream) -> Result<(), String> {
        if which >= 6 {
            let which = which - 6;
            let j = Job::Experts { name: self.names[id / EXPERTS * 2 + which].clone(), mi: id / EXPERTS, e0: id % EXPERTS, e1: id % EXPERTS + 1, which };
            return run(g, &j, buf, std::ptr::null_mut(), s, &self.store, &self.kinds, std::ptr::null_mut());
        }
        // thirds of both matrices: the drive and the processor get through them side by side
        let (w, i) = (which / 3, which % 3);
        let (n, kind, t) = (N / 3, self.kinds[id / EXPERTS], g.tensor(&self.names[id / EXPERTS * 2 + w])?);
        let d = g.read(t, (id % EXPERTS * 3 + i) * n, n, buf)?;
        unsafe {
            let dst = self.store.load_to(id).add(w * kind.down_at());
            if !kind.mx() { put(t.ty, d, dst, i * n / 256) } else if w == 1 { pack2(d.as_ptr(), dst, i * PIECES / 3..(i + 1) * PIECES / 3) } else { pack1(d, dst, i * W_SCL / 3..(i + 1) * W_SCL / 3) }
        }
        self.store.loaded(id, kind.size(), std::ptr::null_mut(), s);
        Ok(())
    }
    /// How many experts there are, the draft head's included.
    pub fn all(&self) -> usize { (MOE + self.draft.is_some() as usize) * EXPERTS }
    pub fn moe_blocks(&self) -> Vec<usize> { self.blocks.iter().enumerate().filter(|b| matches!(b.1.ffn, Ffn::Moe(_))).map(|b| b.0).collect() }
    pub fn code(&self) -> &'static [u8] { if self.iq { crate::hip::gpu().nemochonki() } else { crate::hip::gpu().nemochonk() } }
    pub fn slot(&self) -> usize { self.classes.1.large() }
    pub fn places(&self) -> Sizes { self.classes.1.clone() }
    pub fn class(&self, id: usize) -> u8 { self.classes.0[id / EXPERTS] }
    pub fn size(&self, id: usize) -> usize { self.kinds[id / EXPERTS].size() }
    /// Microseconds a thread pool needs for one expert from RAM, and for one token of one expert.
    /// See `Lists`: the kernels need no expert's number.
    pub fn mark(&self) -> u32 { 0 }
    pub fn cost(&self) -> (f64, f64) { if self.iq { super::experts::IQ_COST } else { super::experts::COST } }
    /// How often each expert is used, if that is known before the first word.
    pub fn usual() -> Option<Vec<f32>> { Some(USAGE.iter().map(|&x| (x as f32 / 255.0).powi(2)).collect()) }
    pub fn timed(&self) -> Option<(f64, f64)> { Some(if self.iq { super::experts::IQ_TIMED } else { super::experts::TIMED }) }
    pub fn weights(&self, id: usize) -> E { E { p: self.expert(id), kind: self.kinds[id / EXPERTS] } }
    pub fn expert(&self, id: usize) -> *const u8 { self.store.at(id) }
}

/// Places for experts of these formats: a few classes of sizes. The draft head's experts (MXFP4) are larger than the model's and would be
/// alone in their class; if RAM is short, there would be too few places for them. So the three largest layers share it.
fn classes(kinds: &[Kind]) -> (Vec<u8>, Sizes) {
    let mut size: Vec<usize> = kinds.iter().map(|k| k.size()).collect();
    if let Some(&draft) = size.get(MOE) {
        let mut by: Vec<usize> = (0..MOE).collect();
        by.sort_by_key(|&i| std::cmp::Reverse(size[i]));
        for &i in &by[..3] { size[i] = size[i].max(draft); }
    }
    Sizes::of(&size)
}
/// Formats of large matrices with 1 to 6 bits per weight, in blocks of 256.
fn few_bits(ty: u32) -> bool { mixed::ALL.contains(&ty) && ty != gguf::Q8_0 && ty != gguf::Q2_0 }
/// Those of them that the kernels read (`with_part` in nemochonk.cpp); the others are rounded to 8 bits.
fn kept(ty: u32) -> bool { few_bits(ty) && !matches!(ty, gguf::Q2_K | gguf::Q3_K | gguf::Q5_K | gguf::Q6_K) }

/// 32 weights of Q8_0 (`unit` times whole numbers) as a block of MXFP4: its 16 bytes, and the exponent of the power of two that fits best.
fn four_bits(q: &[i8], unit: f32) -> ([u8; 16], u8) {
    const SIZE: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    const HALFWAY: [f32; 7] = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0];
    let most = q.iter().map(|x| x.unsigned_abs()).max().unwrap() as f32 * unit.abs();
    if most == 0.0 { return ([0; 16], 1); }
    let top = (most / 6.0).log2().ceil().clamp(-125.0, 120.0) as i32;
    let fit = |e: i32| {
        let (by, mut c, mut off) = (unit * (-e as f32).exp2(), [0u8; 32], 0.0);
        for (c, &q) in c.iter_mut().zip(q) {
            let v = q as f32 * by;
            let k = HALFWAY.iter().map(|&h| (v.abs() > h) as u8).sum::<u8>();
            off += (v.abs() - SIZE[k as usize]).powi(2);
            *c = k | ((v < 0.0) as u8) << 3;
        }
        (off * (2.0 * e as f32).exp2(), e, c)
    };
    let (a, b) = (fit(top - 1), fit(top));
    let (_, e, c) = if a.0 < b.0 { a } else { b };
    (std::array::from_fn(|i| c[i] | c[i + 16] << 4), (e + 127) as u8)
}
/// `Draft::few`, made from the head as it lies in VRAM, whatever the file has. `s`: the loader's stream, since one more would share a queue with the others.
fn few(s: &Stream, head: &Mat, file: &Gguf, threads: usize, vram: &mut usize) -> Result<(Ptr, Ptr), String> {
    let (nw, ns) = (FEW * H, FEW * H / 32);
    let (mut w, mut sc, mut to, mut ts) = (vec![0i8; nw], vec![0u16; ns], vec![[0u8; 16]; ns], vec![0u8; ns]);
    let part = ns.div_ceil(threads.max(1)).next_multiple_of(8);
    if head.mixed() {                                      // from the file, by way of 8 bits
        let mut buf = Aligned::new();
        let t = file.tensor("output.weight")?;
        let d = file.read(t, 0, nw, &mut buf)?;
        let each = t.bytes_of(256);
        std::thread::scope(|h| for ((d, w), sc) in d.chunks(part / 8 * each).zip(w.chunks_mut(part * 32)).zip(sc.chunks_mut(part)) {
            h.spawn(move || for (i, b) in d.chunks_exact(each).enumerate() {
                for (j, v) in mixed::weights(t.ty, b).chunks_exact(32).enumerate() {
                    let (a, q) = q8_block(&std::array::from_fn(|i| v[i] as f32));
                    sc[i * 8 + j] = a;
                    w[(i * 8 + j) * 32..][..32].copy_from_slice(&q);
                }
            });
        });
    } else {
        s.copy_d2h(w.as_mut_ptr() as _, head.w, nw);
        s.copy_d2h(sc.as_mut_ptr() as _, head.s, ns * 2);
        s.sync();
    }
    std::thread::scope(|t| for (((w, sc), to), ts) in w.chunks(part * 32).zip(sc.chunks(part)).zip(to.chunks_mut(part)).zip(ts.chunks_mut(part)) {
        t.spawn(move || {
            let mut unit = vec![0f32; sc.len().next_multiple_of(16)];
            let mut half = sc.to_vec(); half.resize(unit.len(), 0);
            unsafe { crate::cpu::half_to_f32(half.as_ptr(), unit.as_mut_ptr(), unit.len()) };
            for (i, q) in w.chunks_exact(32).enumerate() { (to[i], ts[i]) = four_bits(q, unit[i]); }
        });
    });
    let mut v = Vram::new();
    let at = (v.get(nw / 2), v.get(ns));
    s.copy_h2d(at.0, to.as_ptr() as _, nw / 2);
    s.copy_h2d(at.1, ts.as_ptr(), ns);
    s.sync();
    *vram += v.total;
    Ok(at)
}

impl Draft {
    fn load(g: &Gguf, threads: usize, iq: bool) -> Result<(Draft, usize, Vec<Job>, Kind), String> {
        let b = BLOCKS;
        let n = |s: &str| format!("blk.{b}.{s}.weight");
        let mut l = Loader { g, jobs: vec![], v: Vram::new(), s: Stream::new(), iq };
        let d = Draft {
            e_norm: l.floats(&n("nextn.enorm"))?, h_norm: l.floats(&n("nextn.hnorm"))?, join: l.mat(&[(n("nextn.eh_proj"), H)], 2 * H)?, attn_norm: l.floats(&n("attn_norm"))?,
            attn: l.attn(b, 0)?, ffn_norm: l.floats(&n("ffn_norm"))?, moe: l.moe(b, 0, false)?, norm: l.floats(&n("nextn.shared_head_norm"))?, few: None,
        };
        let kind = l.experts(b, MOE)?;
        let later = l.run(threads, std::ptr::null_mut())?;
        Ok((d, l.v.total, later, kind))
    }
}

/// Decode one element of a raw tensor read, at element index `ei`.
#[inline]
fn dec_el(ty: u32, d: &[u8], ei: usize) -> f32 {
    match ty {
        gguf::BF16 => gguf::bf16_to_f32(u16::from_le_bytes(d[ei * 2..ei * 2 + 2].try_into().unwrap())),
        gguf::F16 => gguf::f16_to_f32(u16::from_le_bytes(d[ei * 2..ei * 2 + 2].try_into().unwrap())),
        _ => f32::from_le_bytes(d[ei * 4..ei * 4 + 4].try_into().unwrap()),
    }
}

/// Quantize 32 f32 values into one Q8_0 block:
/// the max-abs scale is rounded to f16 first, then values are scaled by the reciprocal of that f16 scale.
#[inline]
fn q8_block(vals: &[f32; 32]) -> (u16, [i8; 32]) {
    let s = f32_to_f16(vals.iter().fold(0f32, |m, &x| m.max(x.abs())) / 127.0);
    let up = if s == 0 { 0.0 } else { gguf::f16_to_f32(s).recip() };
    let mut q = [0i8; 32];
    for i in 0..32 { q[i] = if s == 0 { 0 } else { (vals[i] * up).round().clamp(-127.0, 127.0) as i8 }; }
    (s, q)
}

fn run(g: &Gguf, j: &Job, buf: &mut Aligned, stage: *mut u8, s: &Stream, store: &Store, kinds: &[Kind], embed: *mut u8) -> Result<(), String> {
    match j {
        Job::Q8 { name, from, rows, to, at } => {
            let k = to.k;
            let t = g.tensor(name)?;
            let n = rows * k;
            let nb = n / 32;
            let d = g.read(t, from * k, n, buf)?;
            let sc = unsafe { stage.add(n) };
            if t.ty == gguf::Q8_0 {
                for b in 0..nb {
                    unsafe {
                        std::ptr::copy_nonoverlapping(d.as_ptr().add(b * 34), sc.add(b * 2), 2);
                        std::ptr::copy_nonoverlapping(d.as_ptr().add(b * 34 + 2), stage.add(b * 32), 32);
                    }
                }
            } else if few_bits(t.ty) {
                for (i, b) in d.chunks_exact(t.bytes_of(256)).enumerate() {
                    for (j, v) in mixed::weights(t.ty, b).chunks_exact(32).enumerate() {
                        let (sf, q) = q8_block(&std::array::from_fn(|i| v[i] as f32));
                        unsafe {
                            std::ptr::copy_nonoverlapping(sf.to_le_bytes().as_ptr(), sc.add((i * 8 + j) * 2), 2);
                            std::ptr::copy_nonoverlapping(q.as_ptr() as *const u8, stage.add((i * 8 + j) * 32), 32);
                        }
                    }
                }
            } else {
                // BF16 / F16 dense weights: decode, then quantize each 32-element block to Q8_0
                let mut vals = [0f32; 32];
                for b in 0..nb {
                    for i in 0..32 { vals[i] = dec_el(t.ty, d, b * 32 + i); }
                    let (sf, q) = q8_block(&vals);
                    let sfb = sf.to_le_bytes();
                    unsafe {
                        std::ptr::copy_nonoverlapping(sfb.as_ptr(), sc.add(b * 2), 2);
                        std::ptr::copy_nonoverlapping(q.as_ptr() as *const u8, stage.add(b * 32), 32);
                    }
                }
            }
            s.copy_h2d(to.w + (at * k) as Ptr, stage, n);
            s.copy_h2d(to.s + (at * k / 32 * 2) as Ptr, sc, nb * 2);
            s.sync();
        }
        Job::Mix { name, from, rows, k, to } => {
            let t = g.tensor(name)?;
            let (n, each, ty) = (rows * k, t.bytes_of(256), to.fmt as u32);
            let d = g.read(t, from * k, n, buf)?;
            let (all, mine) = (mixed::places(ty, to.rows as usize * k), mixed::places(ty, n));
            let part: [*mut u8; 4] = std::array::from_fn(|i| unsafe { stage.add(mine[i]) });
            for (i, b) in d.chunks_exact(each).enumerate() { unsafe { mixed::store(ty, &mixed::read(t.ty, b), part, i, |c| i * 8 + c) }; }
            for i in 0..4 {
                let len = mine[i + 1] - mine[i];
                if len > 0 { s.copy_h2d(to.w + (all[i] + from * len / rows) as Ptr, part[i], len); }
            }
            s.sync();
        }
        Job::Experts { name, mi, e0, e1, which } => {
            let (t, kind) = (g.tensor(name)?, kinds[*mi]);
            let (d, each) = (g.read(t, e0 * N, (e1 - e0) * N, buf)?, t.bytes_of(N));
            for e in *e0..*e1 {
                let src = &d[(e - e0) * each..][..each];
                let id = mi * EXPERTS + e;
                let dst = unsafe { store.load_to(id).add(which * kind.down_at()) };
                if !kind.mx() { unsafe { put(t.ty, src, dst, 0) } } else if *which == 1 { unsafe { pack2(src.as_ptr(), dst, 0..PIECES) } } else { unsafe { pack1(src, dst, 0..W_SCL) } }
                store.loaded(id, kind.size(), stage, s);
            }
        }
        Job::Embed { from, rows } => {
            let t = g.tensor("token_embd.weight")?;
            let n = rows * H;
            let d = g.read(t, from * H, n, buf)?;
            let out = unsafe { embed.add(from * 96 * 34) };
            if t.ty == gguf::Q8_0 {
                unsafe { std::ptr::copy_nonoverlapping(d.as_ptr(), out, d.len()) };
            } else {
                // BF16 / F32 / F16 token_embd: decode and quantize each block into the Q8_0-row layout
                let mut vals = [0f32; 32];
                for b in 0..n / 32 {
                    for i in 0..32 { vals[i] = dec_el(t.ty, d, b * 32 + i); }
                    let (sf, q) = q8_block(&vals);
                    let sfb = sf.to_le_bytes();
                    unsafe {
                        std::ptr::copy_nonoverlapping(sfb.as_ptr(), out.add(b * 34), 2);
                        std::ptr::copy_nonoverlapping(q.as_ptr() as *const u8, out.add(b * 34 + 2), 32);
                    }
                }
            }
        }
    }
    Ok(())
}

/// The blocks `bs` of W1: the scales go behind all the weights. `src` begins with the first of them, `dst` is all of W1.
pub(super) unsafe fn pack1(src: &[u8], dst: *mut u8, bs: std::ops::Range<usize>) {
    for (x, b) in src.chunks_exact(17).zip(bs) {
        *dst.add(W_NIB + b) = x[0];
        std::ptr::copy_nonoverlapping(x.as_ptr().add(1), dst.add(b * 16), 16);
    }
}

/// F32 values as Q8_0 blocks: one f16 scale per 32 (the amax over 127), then rounded values (the rounding of qwen4's as_q8).
fn q8_0(x: &[f32]) -> (Vec<u8>, Vec<u8>) {
    let (mut q, mut d) = (Vec::with_capacity(x.len()), Vec::with_capacity(x.len() / 32 * 2));
    for c in x.chunks_exact(32) {
        let (s, v) = q8_block(c.try_into().unwrap());
        d.extend(s.to_le_bytes());
        q.extend(v.map(|x| x as u8));
    }
    (q, d)
}

#[cfg(test)]
mod tests {
    use super::{dec_el, four_bits, q8_0, q8_block};
    use crate::gguf;

    #[test]
    fn f32_becomes_q8_0_blocks() {
        let mut x = vec![0.0f32; 64];
        x[0] = 1.0; x[1] = -2.0; x[2] = 0.5;
        let (q, d) = q8_0(&x);
        assert_eq!(q.len(), 64);
        assert_eq!(d.len(), 4); // two blocks, one f16 scale each
        let s = gguf::f16_to_f32(u16::from_le_bytes([d[0], d[1]]));
        assert!((s - 2.0 / 127.0).abs() < 0.001, "scale {s}");
        assert_eq!(q[1], (-127i8) as u8); // -2 rides the clamp: 2 is the block amax
        assert_eq!(q[3], 0);
        for (i, v) in x.iter().enumerate() {
            let back = (q[i] as i8) as f32 * s;
            assert!((back - *v).abs() <= s / 2.0 + 1e-6, "{i}: {v} -> {back}");
        }
        assert_eq!(&d[2..], &[0, 0]); // the all-zero block keeps a zero scale
        assert!(q[32..].iter().all(|&b| b == 0));
    }

    /// What the loader makes of a BF16, F16 or F32 tensor's bytes is what q8_0 makes of the same values.
    #[test]
    fn dense_weights_become_q8_0_however_they_are_stored() {
        // 8 significant digits, so that BF16, F16 and F32 all hold them exactly; the third block is zero
        let x: Vec<f32> = (0..96).map(|i| if i >= 64 { 0.0 } else { ((i * 37 % 255) as f32 - 127.0) / 256.0 }).collect();
        let bf16: Vec<u8> = x.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect();
        let f16: Vec<u8> = x.iter().flat_map(|v| gguf::f32_to_f16(*v).to_le_bytes()).collect();
        let f32s: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (q, d) = q8_0(&x);
        for (ty, bytes) in [(gguf::BF16, bf16), (gguf::F16, f16), (gguf::F32, f32s)] {
            for b in 0..3 {
                let vals: [f32; 32] = std::array::from_fn(|i| dec_el(ty, &bytes, b * 32 + i));
                assert_eq!(vals[..], x[b * 32..b * 32 + 32], "type {ty}, block {b}");
                let (s, v) = q8_block(&vals);
                assert_eq!(s.to_le_bytes(), d[b * 2..b * 2 + 2]);
                assert_eq!(v.map(|x| x as u8), q[b * 32..b * 32 + 32]);
            }
        }
    }

    #[test] fn weights_in_four_bits() {
        let lut = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let back = |b: &([u8; 16], u8)| -> Vec<f32> { (0..32).map(|i| { let c = b.0[i % 16] >> (i / 16 * 4) & 15; lut[c as usize & 7] * if c > 7 { -1.0 } else { 1.0 } * (b.1 as f32 - 127.0).exp2() }).collect() };
        // what the format can hold comes back as it was
        let q: Vec<i8> = (0..32).map(|i| [0, 8, 16, 24, 32, 48, 64, 96][i % 8] * if i % 3 == 0 { -1 } else { 1 }).collect();
        for unit in [1.0 / 16.0, 0.25, 1.0 / 4096.0] { assert_eq!(back(&four_bits(&q, unit)), q.iter().map(|&x| x as f32 * unit).collect::<Vec<_>>()); }
        // anything else to within half a step, a third of the largest at most
        let q: Vec<i8> = (0..32).map(|i| (i * 53 % 255 - 127) as i8).collect();
        for unit in [0.00031f32, 0.0177, -0.002] { for (a, &b) in back(&four_bits(&q, unit)).iter().zip(&q) { assert!((a - b as f32 * unit).abs() <= 127.0 * unit.abs() / 3.0); } }
        assert_eq!(back(&four_bits(&[0; 32], 0.5)), vec![0.0; 32]);
    }
}
