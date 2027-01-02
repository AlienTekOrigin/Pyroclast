// Hy4.1 flash (hy_v4_flash): geometry, the loader of its trunk weights, its Engram table and its routed experts.
#![allow(dead_code)]
use super::{any, experts, kq, maths};
use super::table::Table;
use crate::gguf::{self, Aligned, Gguf, Tensor};
use crate::hip::{Ptr, Stream};
use crate::mem::{self, gpu_host};
use crate::rows::{Place, Rows};
use crate::store::{Sizes, Store};
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::sync::Mutex;

/// Trunk blocks 0..41; block 42 is the nextn block.
pub const BLOCKS: usize = 42;
pub const ALL_BLOCKS: usize = 43;
pub const NEXTN: usize = 42;
pub const H: usize = 3072;
pub const VOCAB: usize = 120832;
pub const DENSE_FFN: usize = 13824;
pub const EXPERTS: usize = 512;
pub const KX: usize = 16;
pub const M: usize = 1536;
pub const LATENT: usize = 1536;
pub const SHARED: usize = 1;
pub const QR: usize = 1024;
pub const KVR: usize = 512;
pub const ROT: usize = 64;
pub const KEY_MLA: usize = 256;
pub const NOPE: usize = KEY_MLA - ROT;
pub const KEY_LEN: usize = KVR + ROT;
pub const VAL_MLA: usize = 256;
pub const HEADS_SPARSE: usize = 32;
pub const HEADS_SWA: usize = 64;
pub const SWA: usize = 512;
pub const ROPE_BASE: f64 = 10_000_000.0;
pub const ROPE_BASE_SWA: f64 = 10_000.0;
/// Hy4's interleaved M-RoPE sections over the 32 rotary pairs: 12 temporal, 10 height, 10 width, 0 extra.
pub const ROPE_SECTIONS: [i64; 4] = [12, 10, 10, 0];
pub const NORM_EPS: f64 = 1e-5;
pub const INDEXER_HEADS: usize = 16;
pub const INDEXER_KEY: usize = 128;
pub const KPOOL: usize = 4;
pub const TOP_K: usize = 2048;
pub const HC: usize = 4;
pub const HC_MIX: usize = 2 * HC;
pub const HC_EPS: f64 = 1e-6;
pub const HC_MAG: f64 = 2.0;
pub const ENGRAM_LAYERS: [usize; 4] = [1, 11, 21, 31];
pub const ENGRAM_MODULES: usize = 4;
pub const ENGRAM_NGRAM: usize = 3;
pub const ENGRAM_HEADS: usize = 8;
pub const ENGRAM_COLS: usize = 16;
pub const ENGRAM_ROW: usize = 96;
pub const ENGRAM_ROWS: usize = 660_006_416;
pub const ENGRAM_PAD_ID: usize = 120002;
pub const ENGRAM_EPS: f64 = 1.1920929e-7;
pub const CLAMP: f64 = 10.0;
pub const EXPERT_SCALE: f64 = 3.998;
pub const NORM_CLAMP: f64 = 6.103515625e-5;
/// The sparse trunk blocks that own an indexer; block 42 (nextn) is sparse too but outside the trunk arrays.
pub const INDEXER_LAYERS: [usize; 12] = [0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41];
/// Sparse blocks including the nextn block.
pub const SPARSE_LAYERS: [usize; 13] = [0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, NEXTN];
pub const MOE_START: usize = 1;
pub const MOE_COUNT: usize = BLOCKS - MOE_START;
pub const PIECES: [u8; 2] = [3, 3];
/// Sentinel in `Model::kinds` for block 42's BF16-from-file Q8_0 experts (the `experts.rs` layout).
pub const NEXTN_KIND: u16 = u16::MAX;
const EXPS: [&str; 3] = ["gate", "up", "down"];
const STAGE: usize = 24 << 20;

/// How often each trunk expert is used, as 255 times the root of its share of all routed selections.
static USAGE: &[u8; MOE_COUNT * EXPERTS] = include_bytes!("usage.bin");
/// The usual routing share of a trunk expert, 0 for block 42's experts.
pub fn prior(e: usize) -> f32 { USAGE.get(e).map_or(0.0, |&x| (x as f32 / 255.0).powi(2)) }

pub fn is_sparse(il: usize) -> bool { SPARSE_LAYERS.contains(&il) }
pub fn is_swa(il: usize) -> bool { il < ALL_BLOCKS && !is_sparse(il) }
pub fn head_count(il: usize) -> usize { if is_sparse(il) { HEADS_SPARSE } else { HEADS_SWA } }
pub fn has_indexer(il: usize) -> bool { INDEXER_LAYERS.contains(&il) }
pub fn engram_index(il: usize) -> Option<usize> { ENGRAM_LAYERS.iter().position(|&x| x == il) }

/// A matrix in VRAM. `fmt` 0 is the fast Q8_0 layout: int8 [n][k], then one f16 scale per 32 columns. Any other `fmt` is a GGUF
/// type in the shared `any.rs` row-major layout (or raw BF16/F16 values).
#[derive(Clone, Copy, Default)]
pub struct Mat { pub w: Ptr, pub s: Ptr, pub k: usize, pub n: usize, pub fmt: u32 }
impl Mat {
    pub fn bytes(&self) -> usize {
        if self.fmt == 0 { self.n * self.k + self.n * self.k / 16 }
        else if matches!(self.fmt, gguf::BF16 | gguf::F16) { self.n * self.k * 2 }
        else { any::size(self.fmt, self.n * self.k) }
    }
}

/// A matrix with per-head tiled blocks. `fmt` 0 is Q8_0 as kernels/qwen4.cpp reads it; BF16/F16 is raw row-major per head.
#[derive(Clone, Copy, Default)]
pub struct TiledQ8 { pub w: Ptr, pub s: Ptr, pub k: usize, pub n: usize, pub heads: usize, pub fmt: u32 }
impl TiledQ8 {
    pub fn bytes(&self) -> usize {
        if self.fmt == 0 { self.heads * self.n * self.k + self.heads * self.n * self.k / 16 } else { self.heads * self.n * self.k * 2 }
    }
}

/// The output head: `fmt` 0 is BF16 as it lies in the file; otherwise the exchange format of `Mat`.
#[derive(Clone, Copy, Default)]
pub struct OutHead { pub w: Ptr, pub k: usize, pub n: usize, pub fmt: u32 }
/// Hyper-connection mixers for one half layer: fn [4H][8], base [8], scale [2].
#[derive(Clone, Copy, Default)]
pub struct Half { pub func: Ptr, pub base: Ptr, pub scale: Ptr }
/// The output head's hyper-connection mixer: fn [4H][4], base [4], scale [1].
#[derive(Clone, Copy, Default)]
pub struct HeadMix { pub func: Ptr, pub base: Ptr, pub scale: Ptr }

pub struct Indexer {
    pub attn_k: Mat, pub attn_q_b: Mat, pub k_norm: Ptr, pub proj: Ptr,
    pub comp_ape: Ptr, pub comp_gate: Mat, pub comp_gate_f32: Ptr, pub comp_norm: Ptr, pub comp_value: Mat, pub comp_value_f32: Ptr,
}
pub struct Engram {
    pub gate: Ptr, pub hc_scale: Ptr, pub kv: Mat, pub kv_b: Ptr, pub lookup_norm: Ptr, pub pre_gamma: Ptr,
}
pub struct Attn {
    pub norm: Ptr,
    pub q_a: Mat, pub q_a_norm: Ptr, pub q_b: Mat,
    pub kv_a_mqa: Mat, pub kv_a_norm: Ptr,
    pub k_b: TiledQ8, pub v_b: TiledQ8,
    pub gate: Mat, pub output: Mat, pub sinks: Ptr,
    pub post_norm: Ptr,
    pub indexer: Option<Indexer>,
}
pub struct Moe {
    pub router: Ptr, pub bias: Ptr,
    pub routed_down: Mat, pub routed_up: Mat,
    pub shared_gate: Mat, pub shared_up: Mat, pub shared_down: Mat,
    pub kind: u16,
}
pub enum Ffn {
    Dense { gate: Mat, up: Mat, down: Mat },
    Moe(Box<Moe>),
}
pub struct Block {
    pub hc_attn: Half, pub hc_ffn: Half,
    pub attn: Attn,
    pub ffn_norm: Ptr, pub post_ffw_norm: Ptr,
    pub ffn: Ffn,
    pub engram: Option<Engram>,
}
pub struct Model {
    pub blocks: Vec<Block>,
    pub head: OutHead,
    pub output_norm: Ptr,
    pub head_hc: HeadMix,
    pub draft: Option<super::draft::Drafter>,
    pub table: Table,
    pub rows: Rows,
    pub store: Store,
    /// classes of the routed experts, by MoE layer (compact: layer 0 is block 1)
    classes: (Vec<u8>, Sizes),
    /// Expert format per MoE layer: a kq::KINDS index for legacy files, an any::kind for files of arbitrary formats, or `NEXTN_KIND`.
    pub kinds: Vec<u16>,
    /// Whether routed experts use the shared `any.rs` layout and kernels instead of the legacy kq layout.
    pub expert_any: bool,
    /// Format of the token embedding table: 0 for the fast Q8_0 layout, else a GGUF type.
    pub embed_fmt: u32,
    names: Vec<String>,
    pub source: Option<Gguf>,
    later: Vec<Job>,
    pub host: usize,
    pub embed_dev: Ptr,
    pub ctx: usize,
    pub vram: usize,
    /// The file carries hy_v4_flash.rope.dimension_sections; otherwise pictures use the fixed Hy4.1 sections [12, 10, 10, 0].
    pub rope_sections: bool,
    /// Format of the Engram table in the second shard: F8 or IQ4_NL.
    pub table_ty: u32,
}
unsafe impl Send for Model {}
unsafe impl Sync for Model {}

fn key(k: &str) -> String { format!("hy_v4_flash.{k}") }
fn int(g: &Gguf, k: &str) -> Option<i64> { g.int(&key(k)) }
fn float(g: &Gguf, k: &str) -> Option<f64> { match g.meta.get(&key(k)) { Some(gguf::Value::Float(x)) => Some(*x), _ => None } }
fn flag(g: &Gguf, k: &str) -> Option<bool> {
    match g.meta.get(&key(k)) {
        Some(gguf::Value::Int(x)) => Some(*x != 0),
        Some(gguf::Value::Float(x)) => Some(*x != 0.0),
        _ => None,
    }
}
fn ints<'a>(g: &'a Gguf, k: &str) -> Option<&'a [i64]> { match g.meta.get(&key(k)) { Some(gguf::Value::Ints(v)) => Some(v), _ => None } }
fn floats<'a>(g: &'a Gguf, k: &str) -> Option<&'a [f64]> { match g.meta.get(&key(k)) { Some(gguf::Value::Floats(v)) => Some(v), _ => None } }
fn bools(g: &Gguf, k: &str) -> Option<Vec<bool>> {
    match g.meta.get(&key(k)) {
        Some(gguf::Value::Ints(v)) => Some(v.iter().map(|&x| x != 0).collect()),
        Some(gguf::Value::Floats(v)) => Some(v.iter().map(|&x| x != 0.0).collect()),
        _ => None,
    }
}

pub(crate) fn want(g: &Gguf, name: &str, ty: u32, dims: &[usize]) -> Result<(), String> {
    let t = g.tensor(name)?;
    // what is calculated in f32 may be shorter in the file: it is opened when it is loaded
    if !(t.ty == ty || ty == gguf::F32 && opens(t.ty, t.count())) || t.dims.as_slice() != dims {
        return Err(format!("{name}: expected type {ty} {dims:?}, found type {} {:?}", t.ty, t.dims));
    }
    Ok(())
}

/// A small matrix that is calculated with in Q8_0 or else in f32.
fn want_small(g: &Gguf, name: &str, dims: &[usize]) -> Result<(), String> {
    let t = g.tensor(name)?;
    if !opens(t.ty, t.count()) || t.dims.as_slice() != dims { return Err(format!("{name}: expected a supported matrix {dims:?}, found type {} {:?}", t.ty, t.dims)); }
    Ok(())
}

/// A dense matrix format that the kernels calculate with as it is (`p_any`): all of any.rs but those with an f16 per 32 weights that is added.
fn mat_ok(ty: u32) -> bool { matches!(ty, gguf::BF16 | gguf::F16) || any::takes(ty) && !kq::adds(ty) }
/// Formats that `numbers` opens to f32.
fn opens(ty: u32, count: usize) -> bool { matches!(ty, gguf::F32 | gguf::BF16 | gguf::F16) || any::takes(ty) && count % 256 == 0 }
/// All numbers of a tensor as f32.
fn numbers(g: &Gguf, name: &str) -> Result<Vec<f32>, String> {
    let t = g.tensor(name)?;
    if matches!(t.ty, gguf::F32 | gguf::BF16 | gguf::F16) { return g.floats(name); }
    let mut b = Aligned::new();
    Ok(g.read(t, 0, t.count(), &mut b)?.chunks_exact(kq::bytes(t.ty)).flat_map(|b| kq::values(t.ty, b)).collect())
}
/// What the kernels call a tiled matrix in f32 (T_F32 in kernels/hy4.cpp).
const TILED_F32: u32 = 255;
/// Formats whose numbers are an f16 per 32 times a signed byte: the same as Q8_0 then.
fn like_q8(ty: u32) -> bool { matches!(ty, gguf::Q8_0 | gguf::Q4_0 | gguf::Q5_0 | gguf::IQ4_NL | gguf::Q2_0 | gguf::Q1_0) }
/// A routed-expert format the generic expert kernels accept.
fn expert_ok(ty: u32) -> bool { any::takes(ty) }
/// The old fixed Hy4 expert table only knows Q4_K, Q5_K, Q6_K and IQ4_XS.
fn legacy_kind(g: &Gguf, b: usize) -> Option<usize> {
    let n = |s: &str| format!("blk.{b}.{s}");
    let (gate, up, down) = (g.tensor(&n("ffn_gate_exps.weight")).ok()?.ty, g.tensor(&n("ffn_up_exps.weight")).ok()?.ty, g.tensor(&n("ffn_down_exps.weight")).ok()?.ty);
    if gate != up || !matches!(gate, gguf::Q4_K | gguf::Q5_K | gguf::IQ4_XS) || !matches!(down, gguf::Q4_K | gguf::Q5_K | gguf::Q6_K | gguf::IQ4_XS) { return None; }
    kq::KINDS.iter().position(|&(u, d)| u == gate && d == down)
}
fn want_mat(g: &Gguf, name: &str, dims: &[usize]) -> Result<(), String> {
    let t = g.tensor(name)?;
    if !(mat_ok(t.ty) || t.ty == gguf::F32) || t.dims.as_slice() != dims { return Err(format!("{name}: expected a supported matrix {dims:?}, found type {} {:?}", t.ty, t.dims)); }
    Ok(())
}
fn want_tiled(g: &Gguf, name: &str, dims: &[usize]) -> Result<(), String> {
    let t = g.tensor(name)?;
    if t.ty == gguf::F32 || !opens(t.ty, t.dims[0] * t.dims[1]) || t.dims.as_slice() != dims { return Err(format!("{name}: expected a supported matrix {dims:?}, found type {} {:?}", t.ty, t.dims)); }
    Ok(())
}

fn check_indexer(g: &Gguf, b: usize) -> Result<(), String> {
    let n = |s: &str| format!("blk.{b}.{s}");
    want_mat(g, &n("indexer.attn_k.weight"), &[H, INDEXER_KEY])?;
    want_mat(g, &n("indexer.attn_q_b.weight"), &[QR, INDEXER_HEADS * INDEXER_KEY])?;
    want(g, &n("indexer.k_norm.weight"), gguf::F32, &[INDEXER_KEY])?;
    want(g, &n("indexer.proj.weight"), gguf::F32, &[H, INDEXER_HEADS])?;
    want(g, &n("indexer_compressor_ape.weight"), gguf::F32, &[INDEXER_KEY, KPOOL])?;
    want_small(g, &n("indexer_compressor_gate.weight"), &[INDEXER_KEY, INDEXER_KEY])?;
    want(g, &n("indexer_compressor_norm.weight"), gguf::F32, &[INDEXER_KEY])?;
    want_small(g, &n("indexer_compressor_value.weight"), &[INDEXER_KEY, INDEXER_KEY])?;
    Ok(())
}

fn check_engram(g: &Gguf, b: usize) -> Result<(), String> {
    let n = |s: &str| format!("blk.{b}.{s}");
    want(g, &n("engram_gate.weight"), gguf::F32, &[H, HC])?;
    want(g, &n("engram_hc_scale.weight"), gguf::F32, &[H, HC])?;
    want_mat(g, &n("engram_kv.weight"), &[LATENT, 5 * H])?;
    want(g, &n("engram_kv_b.weight"), gguf::F32, &[H, 5])?;
    want(g, &n("engram_lookup_norm.weight"), gguf::F32, &[ENGRAM_ROW, ENGRAM_COLS])?;
    want(g, &n("engram_pre_gamma.weight"), gguf::F32, &[H])?;
    Ok(())
}

fn check_block(g: &Gguf, b: usize) -> Result<(), String> {
    let n = |s: &str| format!("blk.{b}.{s}");
    let heads = head_count(b);
    let qdim = heads * KEY_MLA;
    let vdim = heads * VAL_MLA;
    want(g, &n("attn_norm.weight"), gguf::F32, &[H])?;
    want(g, &n("post_attention_norm.weight"), gguf::F32, &[H])?;
    want(g, &n("post_ffw_norm.weight"), gguf::F32, &[H])?;
    want(g, &n("ffn_norm.weight"), gguf::F32, &[H])?;
    for what in ["attn", "ffn"] {
        want(g, &n(&format!("hc_{what}_fn.weight")), gguf::F32, &[4 * H, HC_MIX])?;
        want(g, &n(&format!("hc_{what}_base.weight")), gguf::F32, &[HC_MIX])?;
        want(g, &n(&format!("hc_{what}_scale.weight")), gguf::F32, &[2])?;
    }
    want_mat(g, &n("attn_q_a.weight"), &[H, QR])?;
    want(g, &n("attn_q_a_norm.weight"), gguf::F32, &[QR])?;
    want_mat(g, &n("attn_q_b.weight"), &[QR, qdim])?;
    want_mat(g, &n("attn_kv_a_mqa.weight"), &[H, KEY_LEN])?;
    want(g, &n("attn_kv_a_norm.weight"), gguf::F32, &[KVR])?;
    want_tiled(g, &n("attn_k_b.weight"), &[NOPE, KVR, heads])?;
    want_tiled(g, &n("attn_v_b.weight"), &[KVR, VAL_MLA, heads])?;
    want_mat(g, &n("attn_gate.weight"), &[H, vdim])?;
    want_mat(g, &n("attn_output.weight"), &[vdim, H])?;
    want(g, &n("attn_sinks.weight"), gguf::F32, &[heads])?;
    if has_indexer(b) { check_indexer(g, b)?; }
    if engram_index(b).is_some() { check_engram(g, b)?; }
    if b == 0 {
        want_mat(g, &n("ffn_gate.weight"), &[H, DENSE_FFN])?;
        want_mat(g, &n("ffn_up.weight"), &[H, DENSE_FFN])?;
        want_mat(g, &n("ffn_down.weight"), &[DENSE_FFN, H])?;
    } else {
        want(g, &n("ffn_gate_inp.weight"), gguf::F32, &[H, EXPERTS])?;
        want(g, &format!("blk.{b}.exp_probs_b.bias"), gguf::F32, &[EXPERTS])?;
        want_mat(g, &n("ffn_routed_down.weight"), &[H, LATENT])?;
        want_mat(g, &n("ffn_routed_up.weight"), &[LATENT, H])?;
        want_mat(g, &n("ffn_gate_shexp.weight"), &[H, M])?;
        want_mat(g, &n("ffn_up_shexp.weight"), &[H, M])?;
        want_mat(g, &n("ffn_down_shexp.weight"), &[M, H])?;
        let gate = g.tensor(&n("ffn_gate_exps.weight"))?;
        let up = g.tensor(&n("ffn_up_exps.weight"))?;
        let down = g.tensor(&n("ffn_down_exps.weight"))?;
        for (t, dims) in [(gate, [LATENT, M, EXPERTS]), (up, [LATENT, M, EXPERTS]), (down, [M, LATENT, EXPERTS])] {
            if t.dims.as_slice() != dims { return Err(format!("{}: expected dims {dims:?}, found {:?}", t.name, t.dims)); }
            if !expert_ok(t.ty) { return Err(format!("{}: expert type {} is not supported", t.name, t.ty)); }
        }
    }
    Ok(())
}

fn check_offsets(g: &Gguf) -> Result<(), String> {
    let mut spans: Vec<(usize, u64, u64, String)> = Vec::with_capacity(g.tensors.len());
    for t in g.tensors.values() {
        if t.file >= g.paths.len() { return Err(format!("{}: file {} is outside the model's files", t.name, t.file + 1)); }
        if t.off % 32 != 0 { return Err(format!("{}: offset {} is not 32-byte aligned", t.name, t.off)); }
        let bytes = t.try_bytes_of(t.count()).ok_or_else(|| format!("{}: tensor type {} is not supported", t.name, t.ty))?;
        spans.push((t.file, t.off, t.off + bytes as u64, t.name.clone()));
    }
    spans.sort_by_key(|s| (s.0, s.1));
    for pair in spans.windows(2) {
        let (a, b) = (&pair[0], &pair[1]);
        if a.0 == b.0 && b.1 < a.2 { return Err(format!("{} at {} overlaps {} ending at {}", b.3, b.1, a.3, a.2)); }
    }
    Ok(())
}

impl Model {
    /// Whether this file is a Hy4.1 flash model this loader knows; says what is wrong with it.
    pub fn check(g: &Gguf) -> Result<(), String> {
        match g.meta.get("general.architecture") { Some(gguf::Value::Str(s)) if s == b"hy_v4_flash" => {} a => return Err(format!("this file is not a Hy4.1 flash model but {a:?}")) }
        let total = match int(g, "block_count") {
            Some(n) if n == BLOCKS as i64 => BLOCKS,
            Some(n) if n == ALL_BLOCKS as i64 => ALL_BLOCKS,
            other => return Err(format!("hy_v4_flash.block_count is {other:?}: expected {BLOCKS} or {ALL_BLOCKS}")),
        };
        let has_nextn = total == ALL_BLOCKS;
        if let Some(n) = int(g, "nextn_predict_layers") {
            if n != has_nextn as i64 { return Err(format!("hy_v4_flash.nextn_predict_layers is {n}, inconsistent with block_count {total}")); }
        }
        if !has_nextn && g.tensors.keys().any(|k| k.starts_with("blk.42.")) {
            return Err("the file has block 42 tensors but no nextn block".into());
        }
        let want_int = |k: &str, want: i64| -> Result<(), String> {
            if int(g, k) != Some(want) { Err(format!("hy_v4_flash.{k} is not {want}: only Hy4.1 flash is supported")) } else { Ok(()) }
        };
        for (k, want) in [
            ("embedding_length", H as i64), ("vocab_size", VOCAB as i64),
            ("context_length", 1_048_576), ("leading_dense_block_count", 1),
            ("feed_forward_length", DENSE_FFN as i64), ("expert_count", EXPERTS as i64), ("expert_used_count", KX as i64),
            ("expert_feed_forward_length", M as i64), ("expert_latent_length", LATENT as i64), ("expert_shared_count", SHARED as i64),
            ("expert_gating_func", 2), ("attention.head_count_kv", 1), ("attention.key_length", KEY_LEN as i64),
            ("attention.key_length_mla", KEY_MLA as i64), ("attention.value_length", 512), ("attention.value_length_mla", VAL_MLA as i64),
            ("attention.q_lora_rank", QR as i64), ("attention.kv_lora_rank", KVR as i64), ("attention.sliding_window", SWA as i64),
            ("attention.indexer.head_count", INDEXER_HEADS as i64), ("attention.indexer.key_length", INDEXER_KEY as i64),
            ("attention.indexer.kpool", KPOOL as i64), ("attention.indexer.top_k", TOP_K as i64),
            ("rope.dimension_count", ROT as i64), ("hyper_connection.count", HC as i64),
            ("embedding_length_per_layer_input", ENGRAM_ROW as i64), ("ple.ngram_size", ENGRAM_NGRAM as i64),
            ("ple.heads_per_ngram", ENGRAM_HEADS as i64),
        ] { want_int(k, want)?; }
        let near = |k: &str, want: f64, tol: f64| -> Result<(), String> {
            match float(g, k) { Some(x) if (x - want).abs() <= tol => Ok(()), _ => Err(format!("hy_v4_flash.{k} is not {want}: only Hy4.1 flash is supported")) }
        };
        near("attention.layer_norm_rms_epsilon", NORM_EPS, 1e-9)?;
        near("rope.freq_base", ROPE_BASE, 1e-3)?;
        near("rope.freq_base_swa", ROPE_BASE_SWA, 1e-3)?;
        // The released text file has no rope.dimension_sections key; a VL file may carry it. When present it must be the
        // fixed interleaved sections this engine implements, so the missing key is not silently mistaken for other M-RoPE math.
        if let Some(v) = g.meta.get(&key("rope.dimension_sections")) {
            match v {
                gguf::Value::Ints(s) if s.as_slice() == ROPE_SECTIONS => {}
                _ => return Err("hy_v4_flash.rope.dimension_sections must be [12, 10, 10, 0] when present".into()),
            }
        }
        near("hyper_connection.epsilon", HC_EPS, 1e-9)?;
        near("hyper_connection.magnitude", HC_MAG, 1e-9)?;
        near("expert_weights_scale", EXPERT_SCALE, 1e-5)?;
        let want_flag = |k: &str, want: bool| -> Result<(), String> {
            if flag(g, k) != Some(want) { Err(format!("hy_v4_flash.{k} is not {want}: only Hy4.1 flash is supported")) } else { Ok(()) }
        };
        want_flag("expert_weights_norm", true)?;
        want_flag("attention.indexer.kpool_select_tail", true)?;

        let heads = ints(g, "attention.head_count").ok_or("hy_v4_flash.attention.head_count is missing")?;
        let want_heads: Vec<i64> = (0..total).map(|il| head_count(il) as i64).collect();
        if heads != want_heads.as_slice() { return Err(format!("hy_v4_flash.attention.head_count is not {want_heads:?}: only Hy4.1 flash is supported")); }
        let swa = bools(g, "attention.sliding_window_pattern").ok_or("hy_v4_flash.attention.sliding_window_pattern is missing")?;
        let want_swa: Vec<bool> = (0..total).map(is_swa).collect();
        if swa != want_swa { return Err("hy_v4_flash.attention.sliding_window_pattern is not the Hy4.1 flash pattern".into()); }
        let idx = bools(g, "attention.indexer.types").ok_or("hy_v4_flash.attention.indexer.types is missing")?;
        let want_idx: Vec<bool> = (0..BLOCKS).map(has_indexer).collect();
        if idx != want_idx { return Err("hy_v4_flash.attention.indexer.types is not the Hy4.1 flash pattern".into()); }
        let clamp = floats(g, "swiglu_clamp_exp").ok_or("hy_v4_flash.swiglu_clamp_exp is missing")?;
        if clamp.len() != total || clamp.iter().any(|&x| (x - CLAMP).abs() > 1e-6) { return Err("hy_v4_flash.swiglu_clamp_exp is not 10.0 for every block".into()); }

        let layers = ints(g, "ple.layers").ok_or("hy_v4_flash.ple.layers is missing")?;
        let want_layers: Vec<i64> = ENGRAM_LAYERS.iter().map(|&x| x as i64).collect();
        if layers != want_layers.as_slice() { return Err("hy_v4_flash.ple.layers is not [1, 11, 21, 31]".into()); }
        let mult = ints(g, "ple.layer_multipliers").ok_or("hy_v4_flash.ple.layer_multipliers is missing")?;
        if mult.len() != ENGRAM_MODULES * ENGRAM_NGRAM || mult.iter().any(|&x| x < 0) { return Err("hy_v4_flash.ple.layer_multipliers must hold 4 modules x 3 multipliers".into()); }
        let sizes = ints(g, "ple.head_vocab_sizes").ok_or("hy_v4_flash.ple.head_vocab_sizes is missing")?;
        let from = ints(g, "ple.head_offsets").ok_or("hy_v4_flash.ple.head_offsets is missing")?;
        if sizes.len() != ENGRAM_MODULES * ENGRAM_COLS || from.len() != sizes.len() { return Err("hy_v4_flash engram head arrays must hold 4 modules x 16 heads".into()); }
        let mut at = 0i64;
        for i in 0..sizes.len() {
            let (s, o) = (sizes[i], from[i]);
            if s < 2 || o < 0 || o > i32::MAX as i64 || s > i32::MAX as i64 - o { return Err(format!("hy_v4_flash engram head {i}: bucket range out of range")); }
            if o != at { return Err(format!("hy_v4_flash engram head {i}: offsets are not cumulative (expected {at}, found {o})")); }
            at += s;
        }
        if at != ENGRAM_ROWS as i64 { return Err(format!("hy_v4_flash.ple.head_vocab_sizes sum to {at}, not {ENGRAM_ROWS}")); }
        let map = ints(g, "engram.token_map").ok_or("hy_v4_flash.engram.token_map is missing")?;
        if map.len() != VOCAB || map.iter().any(|&w| w < 0 || w > u32::MAX as i64) { return Err(format!("hy_v4_flash.engram.token_map must hold {VOCAB} word ids")); }
        let pad = int(g, "engram.pad_token_id").ok_or("hy_v4_flash.engram.pad_token_id is missing")?;
        if pad < 0 || pad as usize >= map.len() { return Err("hy_v4_flash.engram.pad_token_id is outside the token map".into()); }

        for name in ["output.weight", "output_hc_base.weight", "output_hc_fn.weight", "output_hc_scale.weight", "output_norm.weight", "token_embd.weight"] {
            g.tensor(name)?;
        }
        want_mat(g, "output.weight", &[H, VOCAB])?;
        want(g, "output_hc_base.weight", gguf::F32, &[HC])?;
        want(g, "output_hc_fn.weight", gguf::F32, &[4 * H, HC])?;
        want(g, "output_hc_scale.weight", gguf::F32, &[1])?;
        want(g, "output_norm.weight", gguf::F32, &[H])?;
        want_mat(g, "token_embd.weight", &[H, VOCAB])?;
        Model::check_table(g)?;
        for b in 0..BLOCKS { check_block(g, b)?; }
        check_offsets(g)?;
        Ok(())
    }

    /// Whether the Engram table has the right size and a format that the kernels read.
    fn check_table(g: &Gguf) -> Result<&gguf::Tensor, String> {
        let x = g.tensor("per_layer_token_embd.weight")?;
        if !(gguf::is_table(x.ty) || gguf::is_hy4_table(x.ty)) || x.dims.as_slice() != [ENGRAM_ROW, ENGRAM_ROWS] {
            return Err(format!("{}: expected a table [{ENGRAM_ROW}, {ENGRAM_ROWS}] in a format for tables, found type {} {:?}", x.name, x.ty, x.dims));
        }
        Ok(x)
    }
    /// The Engram table, in whatever file it is, opened as rows on the drive.
    pub fn table(g: &Gguf) -> Result<Rows, String> {
        let x = Model::check_table(g)?;
        if x.file >= g.paths.len() { return Err("the Engram table is in none of the model's files".into()); }
        let len = std::fs::metadata(&g.paths[x.file]).map_err(|e| format!("{}: {e}", g.paths[x.file].display()))?.len();
        let end = x.off.checked_add(x.bytes_of(x.count()) as u64).ok_or("the Engram table's end overflows")?;
        if end > len { return Err(format!("the Engram table ends at {end}, past the shard's {len} bytes")); }
        Rows::open(Place { path: g.paths[x.file].clone(), off: x.off, row: x.bytes_of(ENGRAM_ROW), rows: ENGRAM_ROWS })
    }

    /// Loads the trunk only: block 42 stays unallocated unless `--draft on` was asked for.
    pub fn load(g: &Gguf, threads: usize) -> Result<Model, String> { Self::load_models(g, threads, false, None) }

    pub fn load_draft(g: &Gguf, threads: usize, with_nextn: bool) -> Result<Model, String> { Self::load_models(g, threads, with_nextn, None) }

    pub fn load_models(g: &Gguf, threads: usize, with_nextn: bool, draft_g: Option<&Gguf>) -> Result<Model, String> {
        Model::check(g)?;
        let with_nextn = with_nextn && draft_g.is_none();
        if with_nextn && !g.tensors.contains_key("blk.42.nextn.eh_proj.weight") {
            return Err("this Hy4 file has no nextn block: --draft on is not available".into());
        }
        if with_nextn { super::draft::check_nextn(g)?; }
        let table = Table::load(g)?;
        let rows = Model::table(g)?;
        let table_ty = g.tensor("per_layer_token_embd.weight")?.ty;
        let emb_ty = g.tensor("token_embd.weight")?.ty;
        let embed_fmt = if emb_ty == gguf::Q8_0 { 0 } else if matches!(emb_ty, gguf::BF16 | gguf::F16) { emb_ty } else { any::own(emb_ty) };
        let embed_bytes = if embed_fmt == 0 { VOCAB * H / 32 * 34 } else if matches!(embed_fmt, gguf::BF16 | gguf::F16) { VOCAB * H * 2 } else { any::size(embed_fmt, VOCAB * H) };
        let mut l = Loader::new(g, false);
        let Plan { blocks, head, output_norm, head_hc, kinds, nextn, expert_any } = plan(&mut l, with_nextn)?;
        for from in (0..VOCAB).step_by(4096) {
            l.jobs.push(Job::Embed { from, rows: 4096.min(VOCAB - from) });
        }
        let t = std::time::Instant::now();
        let (embed, embed_dev) = gpu_host(embed_bytes)?;
        mem::told(embed_bytes, 0, t);
        let (later, now) = std::mem::take(&mut l.jobs).into_iter().partition(|j| matches!(j, Job::Experts { .. }));
        run_all(g, now, threads.max(1), &Store::none(), &kinds, embed, false)?;
        let ctx = g.int("hy_v4_flash.context_length").unwrap_or(1 << 20) as usize;
        let layer_sizes: Vec<usize> = kinds.iter().map(|&k| if k == NEXTN_KIND { experts::SLOT } else if expert_any { any::used(k as usize) } else { kq::used(k as usize) }).collect();
        let classes = Sizes::of(&layer_sizes);
        let mut vram = l.v.total;
        let draft = if let Some(dg) = draft_g {
            let d = super::draft::Dfly::load(dg, threads.max(1))?;
            vram += d.vram;
            Some(super::draft::Drafter::Dfly(Box::new(d)))
        } else { nextn.map(|n| super::draft::Drafter::Nextn(Box::new(n))) };
        let rope_sections = g.meta.contains_key(&key("rope.dimension_sections"));
        Ok(Model { blocks, head, output_norm, head_hc, draft, table, rows, store: Store::none(), classes, kinds, expert_any, embed_fmt, names: vec![], source: None, later, host: embed_bytes + crate::rows::CACHE, embed_dev, ctx, vram, rope_sections, table_ty })
    }

    pub fn all(&self) -> usize { self.kinds.len() * EXPERTS }
    pub fn moe_blocks(&self) -> Vec<usize> { (MOE_START..BLOCKS).collect() }
    pub fn code(&self) -> &'static [u8] { crate::hip::gpu().hy4() }
    pub fn places(&self) -> Sizes { self.classes.1.clone() }
    /// In how many pieces the second matrices of a layer's experts are calculated while writing.
    pub fn pieces(&self, _: usize) -> usize { maths::PIECES }
    pub fn class(&self, id: usize) -> u8 { self.classes.0[id / EXPERTS] }
    pub fn size(&self, id: usize) -> usize {
        match self.kinds[id / EXPERTS] { NEXTN_KIND => experts::SLOT, k if self.expert_any => any::used(k as usize), k => kq::used(k as usize) }
    }
    pub fn slot(&self) -> usize { self.classes.1.large() }
    pub fn mark(&self) -> u32 { 0 }
    pub fn cost(&self) -> (f64, f64) { kq::COST }
    pub fn timed(&self) -> Option<(f64, f64)> { Some(kq::TIMED) }
    pub fn usual() -> Option<Vec<f32>> { Some(USAGE.iter().map(|&x| (x as f32 / 255.0).powi(2)).collect()) }
    /// Whether the routed-expert kernels can compute this kind (all trunk kinds; block 42 uses the BF16-to-Q8 path).
    pub fn gpu_kind(kind: u16) -> bool { kind != NEXTN_KIND }
    /// Whether `kind` is an `any::kind` rather than an index into the legacy `kq::KINDS` table.
    pub fn is_any_kind(kind: u16) -> bool { kind != NEXTN_KIND && kind as usize >= kq::KINDS.len() }
    /// Encoded gate/up and down format bits for the legacy Hy4 expert kernels, or the packed `any::kind`.
    pub fn kernel_kind(kind: u16) -> i32 {
        if Self::is_any_kind(kind) { return kind as i32; }
        let bits = |ty: u32| match ty {
            gguf::Q4_K => 4, gguf::Q5_K => 5, gguf::Q6_K => 6, gguf::IQ4_XS => 14,
            _ => panic!("Hy4 routed expert type {ty} has no kernel"),
        };
        let (up, down) = kq::KINDS[kind as usize];
        (bits(up) << 8) | bits(down)
    }
    pub fn weights(&self, id: usize) -> maths::E {
        match self.kinds[id / EXPERTS] {
            NEXTN_KIND => maths::E { p: self.expert(id), kind: 0, more: std::ptr::null() },
            k if self.expert_any => maths::E { p: self.expert(id), kind: maths::ANY + k as usize, more: std::ptr::null() },
            k => maths::E { p: self.expert(id), kind: k as usize + 1, more: std::ptr::null() },
        }
    }
    pub fn expert(&self, id: usize) -> *const u8 { self.store.at(id) }

    /// The word table for the layers always stays on the SSD.
    pub fn ssd_bytes(&self) -> usize { self.rows.bytes() }

    /// Loads the experts into `places` places in RAM; the ones with an address in `direct` end up there, in VRAM, and only there.
    /// Those in `skip` stay on the SSD.
    pub fn load_experts(&mut self, g: &Gguf, threads: usize, (_seats, places): (Sizes, usize), direct: Vec<Ptr>, skip: &[bool]) -> Result<(), String> {
        let (t, all) = (std::time::Instant::now(), direct.len());
        let (sizes, class) = (self.places(), (0..all).map(|e| self.class(e)).collect());
        let group = sizes.group() * if places < all { 1 } else { 8 };
        self.store = Store::sized_contiguous(sizes, class, places, group, 3, direct, skip.contains(&true))?;
        crate::mem::told(self.store.sizes.at(self.store.locked), self.store.places - self.store.locked, t);
        let skipped = skip.iter().filter(|&&s| s).count();
        crate::logging::info_err(format!("experts in RAM: {:.1} GiB in {:.1} s{}", self.store.sizes.at(self.store.places) as f64 / (1u64 << 30) as f64, t.elapsed().as_secs_f32(),
            if skipped > 0 { format!("; {skipped} of {all} stay on the SSD") } else { String::new() }));
        let mut jobs = std::mem::take(&mut self.later);
        if self.store.on_ssd {
            self.source = Some(g.twin()?);
            self.store.pieces = PIECES;
            self.names = (0..self.kinds.len() * 3).map(|i| format!("blk.{}.ffn_{}_exps.weight", MOE_START + i / 3, EXPS[i % 3])).collect();
            jobs = jobs.into_iter().flat_map(|j| match j {
                Job::Experts { name, b, which, e0, e1 } => {
                    let base = (b - MOE_START) * EXPERTS;
                    (e0..e1).filter(|&e| !skip[base + e]).map(|e| Job::Experts { name: name.clone(), b, which, e0: e, e1: e + 1 }).collect()
                }
                j => vec![j],
            }).collect();
        }
        run_all(g, jobs, threads.max(1), &self.store, &self.kinds, std::ptr::null_mut(), places < all)
    }

    /// Loads one matrix (`which`: 0 gate, 1 up, 2 down) of expert `id` into its place in RAM, for the SSD path.
    pub fn load_part(&self, g: &Gguf, id: usize, which: usize, buf: &mut Aligned, s: &Stream) -> Result<(), String> {
        let layer = id / EXPERTS;
        let b = layer + MOE_START;
        let e = id % EXPERTS;
        let name = self.names.get(layer * 3 + which).cloned().filter(|x| !x.is_empty()).unwrap_or_else(|| format!("blk.{b}.ffn_{}_exps.weight", EXPS[which]));
        let j = Job::Experts { name, b, which, e0: e, e1: e + 1 };
        run(g, &j, buf, std::ptr::null_mut(), s, &self.store, &self.kinds, std::ptr::null_mut())
    }

    /// Brings every missing expert of `ids` from the SSD into RAM, taking free places or copies no longer needed in this layer.
    pub fn ensure_loaded(&self, ids: &[usize]) -> Result<(), String> {
        if !self.store.on_ssd { return Ok(()); }
        let mut missing: Vec<usize> = ids.iter().copied().filter(|&e| !self.store.has(e)).collect();
        missing.sort_unstable();
        missing.dedup();
        if missing.is_empty() { return Ok(()); }
        let g = self.source.as_ref().ok_or("the SSD expert source is not open")?;
        let mut buf = Aligned::new();
        let s = Stream::nowhere();
        for e in missing {
            let cls = self.class(e);
            let place = match self.store.take(cls) {
                Some((p, _, _)) => p,
                None => {
                    let victim = (0..self.all()).find(|&v| self.class(v) == cls && self.store.has(v) && !ids.contains(&v))
                        .ok_or_else(|| format!("no RAM place for expert {e} on the SSD"))?;
                    self.store.release(victim);
                    self.store.take(cls).ok_or_else(|| format!("no RAM place for expert {e} on the SSD after eviction"))?.0
                }
            };
            self.store.begin(e, place, 3);
            for which in 0..3 { self.load_part(g, e, which, &mut buf, &s)?; }
            if !self.store.has(e) { return Err(format!("expert {e} did not become whole from the SSD")); }
        }
        Ok(())
    }
}

#[derive(Clone)]
pub(crate) enum Job {
    /// rows of a Q8_0 tensor -> rows of a Q8_0 device matrix
    Q8 { name: String, from: usize, rows: usize, to: Mat },
    /// rows of a tensor into a generic row-major matrix (any.rs layout, or raw BF16/F16)
    Rows { name: String, from: usize, rows: usize, to: Ptr, n: usize, ty: u32 },
    /// one head of a TiledQ8 tensor
    Tiled { name: String, head: usize, to: TiledQ8 },
    /// one head of a raw BF16/F16 tiled tensor
    TiledRaw { name: String, head: usize, to: TiledQ8 },
    /// rows of the BF16 output head
    Head { name: &'static str, from: usize, rows: usize, to: Ptr, k: usize },
    /// rows of a BF16 tensor converted to a Q8_0 device matrix; `src_k` columns per row, from `col` on, `to.k` of them
    Bf16 { name: String, from: usize, rows: usize, to: Mat, src_k: usize, col: usize },
    /// one head of a BF16 tiled tensor converted to Q8_0
    TiledBf16 { name: String, head: usize, to: TiledQ8 },
    /// rows of the page-locked Q8_0 embedding matrix
    Embed { from: usize, rows: usize },
    /// experts e0..e1 of one MoE block; which: 0 gate, 1 up, 2 down
    Experts { name: String, b: usize, which: usize, e0: usize, e1: usize },
}
fn job_name(j: &Job) -> &str {
    match j { Job::Q8 { name, .. } | Job::Rows { name, .. } | Job::Tiled { name, .. } | Job::TiledRaw { name, .. } | Job::Bf16 { name, .. } | Job::TiledBf16 { name, .. } | Job::Experts { name, .. } => name, Job::Head { name, .. } => name, Job::Embed { .. } => "token_embd.weight" }
}

pub(crate) struct Loader<'a> { g: &'a Gguf, pub(crate) jobs: Vec<Job>, v: crate::mem::Vram, s: Stream, dry: bool }
impl Loader<'_> {
    pub(crate) fn new(g: &Gguf, dry: bool) -> Loader<'_> {
        Loader { g, jobs: vec![], v: if dry { crate::mem::Vram::counting() } else { crate::mem::Vram::new() }, s: if dry { Stream::nowhere() } else { Stream::new() }, dry }
    }
    fn dev<T>(&mut self, v: &[T]) -> Ptr {
        let n = std::mem::size_of_val(v);
        let p = self.v.get(n);
        if !self.dry { self.s.copy_h2d(p, v.as_ptr() as _, n); self.s.sync(); }
        p
    }
    pub(crate) fn vram(&self) -> usize { self.v.total }
    /// A small tensor, f32 on the card whatever the file has.
    pub(crate) fn floats(&mut self, name: &str, n: usize) -> Result<Ptr, String> {
        let t = self.g.tensor(name)?;
        if !opens(t.ty, n) || t.count() != n { return Err(format!("{name}: expected {n} values, found type {} {}", t.ty, t.count())); }
        if self.dry { return Ok(self.v.get(n * 4)); }
        let v = numbers(self.g, name)?;
        Ok(self.dev(&v))
    }
    fn q8_or_f32(&mut self, name: &str, k: usize, n: usize) -> Result<(Mat, Ptr), String> {
        let t = self.g.tensor(name)?;
        if t.dims.as_slice() != [k, n] { return Err(format!("{name}: expected [{k}, {n}], found {:?}", t.dims)); }
        match t.ty {
            gguf::Q8_0 => Ok((self.q8(name, k, n)?, 0)),
            _ => Ok((Mat::default(), self.floats(name, k * n)?)),
        }
    }
    pub(crate) fn q8(&mut self, name: &str, k: usize, n: usize) -> Result<Mat, String> {
        let t = self.g.tensor(name)?;
        if t.ty != gguf::Q8_0 || t.dims.as_slice() != [k, n] { return Err(format!("{name}: expected Q8_0 [{k}, {n}], found type {} {:?}", t.ty, t.dims)); }
        let w = self.v.get(n * k + n * k / 16);
        let m = Mat { w, s: w + (n * k) as Ptr, k, n, fmt: 0 };
        let step = ((8 << 20) / k.max(1)).max(1);
        for from in (0..n).step_by(step) {
            self.jobs.push(Job::Q8 { name: name.into(), from, rows: step.min(n - from), to: m });
        }
        Ok(m)
    }
    /// A dense matrix in whatever format the file has; Q8_0 keeps the fast layout and all other formats use the shared `any` layout.
    pub(crate) fn mat(&mut self, name: &str, k: usize, n: usize) -> Result<Mat, String> {
        let t = self.g.tensor(name)?;
        if t.dims.as_slice() != [k, n] { return Err(format!("{name}: expected [{k}, {n}], found {:?}", t.dims)); }
        if t.ty == gguf::Q8_0 { return self.q8(name, k, n); }
        if t.ty == gguf::F32 {
            // written out in 32 bits, as some files have the indexer's: the model itself has 16
            let w = if self.dry { self.v.get(n * k * 2) } else { let v = crate::picture::exact_bf16(&self.g.floats(name)?, name)?; self.dev(&v) };
            return Ok(Mat { w, s: 0, k, n, fmt: gguf::BF16 });
        }
        if !mat_ok(t.ty) { return Err(format!("{name}: matrix type {} is not supported", t.ty)); }
        if matches!(t.ty, gguf::BF16 | gguf::F16) {
            let w = self.v.get(n * k * 2);
            let m = Mat { w, s: 0, k, n, fmt: t.ty };
            let step = ((STAGE / (2 * k).max(1)).max(1)).min(n);
            for from in (0..n).step_by(step) { self.jobs.push(Job::Rows { name: name.into(), from, rows: step.min(n - from), to: w, n, ty: t.ty }); }
            return Ok(m);
        }
        let ty = any::own(t.ty);
        if k % 256 != 0 || n * k % 256 != 0 { return Err(format!("{name}: type {ty} needs dimensions that are multiples of 256 (found {k} x {n})")); }
        let w = self.v.get(any::size(ty, n * k));
        let m = Mat { w, s: 0, k, n, fmt: ty };
        let step = ((STAGE / (2 * k + k / 8 + 64).max(1)).max(1)).min(n);
        for from in (0..n).step_by(step) { self.jobs.push(Job::Rows { name: name.into(), from, rows: step.min(n - from), to: w, n, ty }); }
        Ok(m)
    }
    pub(crate) fn tiled(&mut self, name: &str, k: usize, n: usize, heads: usize) -> Result<TiledQ8, String> {
        let t = self.g.tensor(name)?;
        if t.dims.as_slice() != [k, n, heads] { return Err(format!("{name}: expected [{k}, {n}, {heads}], found {:?}", t.dims)); }
        let each = heads * n * k;
        if like_q8(t.ty) {
            let w = self.v.get(each + each / 16);
            let m = TiledQ8 { w, s: w + each as Ptr, k, n, heads, fmt: 0 };
            for head in 0..heads { self.jobs.push(Job::Tiled { name: name.into(), head, to: m }); }
            return Ok(m);
        }
        if !opens(t.ty, n * k) || t.ty == gguf::F32 { return Err(format!("{name}: tiled matrix type {} is not supported", t.ty)); }
        let (fmt, wide) = if matches!(t.ty, gguf::BF16 | gguf::F16) { (t.ty, 2) } else { (TILED_F32, 4) };
        let m = TiledQ8 { w: self.v.get(each * wide), s: 0, k, n, heads, fmt };
        for head in 0..heads { self.jobs.push(Job::TiledRaw { name: name.into(), head, to: m }); }
        Ok(m)
    }
    /// A BF16 matrix [src_k, n] converted to a Q8_0 device matrix [k, n] from columns `col` on.
    pub(crate) fn q8_bf16(&mut self, name: &str, k: usize, n: usize, src_k: usize, col: usize) -> Result<Mat, String> {
        let t = self.g.tensor(name)?;
        if t.ty != gguf::BF16 || t.dims.as_slice() != [src_k, n] || col + k > src_k { return Err(format!("{name}: expected BF16 [{src_k}, {n}], found type {} {:?}", t.ty, t.dims)); }
        let w = self.v.get(n * k + n * k / 16);
        let m = Mat { w, s: w + (n * k) as Ptr, k, n, fmt: 0 };
        let step = (((STAGE - STAGE / 16) / (k + k / 16)).max(1)).min(n);
        for from in (0..n).step_by(step) {
            self.jobs.push(Job::Bf16 { name: name.into(), from, rows: step.min(n - from), to: m, src_k, col });
        }
        Ok(m)
    }
    pub(crate) fn tiled_bf16(&mut self, name: &str, k: usize, n: usize, heads: usize) -> Result<TiledQ8, String> {
        let t = self.g.tensor(name)?;
        if t.ty != gguf::BF16 || t.dims.as_slice() != [k, n, heads] { return Err(format!("{name}: expected BF16 [{k}, {n}, {heads}], found type {} {:?}", t.ty, t.dims)); }
        let each = heads * n * k;
        let w = self.v.get(each + each / 16);
        let m = TiledQ8 { w, s: w + each as Ptr, k, n, heads, fmt: 0 };
        for head in 0..heads { self.jobs.push(Job::TiledBf16 { name: name.into(), head, to: m }); }
        Ok(m)
    }
    fn bf16(&mut self, name: &'static str, k: usize, n: usize) -> Result<OutHead, String> {
        let t = self.g.tensor(name)?;
        if t.dims.as_slice() != [k, n] { return Err(format!("{name}: expected [{k}, {n}], found {:?}", t.dims)); }
        if t.ty == gguf::BF16 {
            let w = self.v.get(n * k * 2);
            let step = (STAGE / (2 * k)).max(1);
            for from in (0..n).step_by(step) { self.jobs.push(Job::Head { name, from, rows: step.min(n - from), to: w, k }); }
            return Ok(OutHead { w, k, n, fmt: 0 });
        }
        if !mat_ok(t.ty) { return Err(format!("{name}: output head type {} is not supported", t.ty)); }
        if matches!(t.ty, gguf::F16) {
            let w = self.v.get(n * k * 2);
            let step = (STAGE / (2 * k)).max(1);
            for from in (0..n).step_by(step) { self.jobs.push(Job::Rows { name: name.into(), from, rows: step.min(n - from), to: w, n, ty: gguf::F16 }); }
            return Ok(OutHead { w, k, n, fmt: gguf::F16 });
        }
        let ty = any::own(t.ty);
        if k % 256 != 0 || n * k % 256 != 0 { return Err(format!("{name}: type {ty} needs dimensions that are multiples of 256 (found {k} x {n})")); }
        let w = self.v.get(any::size(ty, n * k));
        let step = ((STAGE / (2 * k + k / 8 + 64).max(1)).max(1)).min(n);
        for from in (0..n).step_by(step) { self.jobs.push(Job::Rows { name: name.into(), from, rows: step.min(n - from), to: w, n, ty }); }
        Ok(OutHead { w, k, n, fmt: ty })
    }
}

struct Plan { blocks: Vec<Block>, head: OutHead, output_norm: Ptr, head_hc: HeadMix, kinds: Vec<u16>, nextn: Option<super::draft::Nextn>, expert_any: bool }

fn plan(l: &mut Loader, with_nextn: bool) -> Result<Plan, String> {
    let mut blocks = Vec::with_capacity(BLOCKS);
    let mut kinds = Vec::with_capacity(MOE_COUNT + with_nextn as usize);
    // Keep the old fixed expert layout when every layer fits it; otherwise use the shared format-agnostic layout for all experts.
    let expert_any = (MOE_START..BLOCKS).any(|b| legacy_kind(l.g, b).is_none());
    if expert_any {
        for b in MOE_START..BLOCKS {
            for s in EXPS {
                let name = format!("blk.{b}.ffn_{s}_exps.weight");
                let ty = l.g.tensor(&name)?.ty;
                if !expert_ok(ty) { return Err(format!("{name}: routed expert type {ty} is not supported")); }
            }
        }
    }
    for b in 0..BLOCKS {
        let n = |s: &str| format!("blk.{b}.{s}");
        let heads = head_count(b);
        let hc_attn = Half { func: l.floats(&n("hc_attn_fn.weight"), 4 * H * HC_MIX)?, base: l.floats(&n("hc_attn_base.weight"), HC_MIX)?, scale: l.floats(&n("hc_attn_scale.weight"), 2)? };
        let hc_ffn = Half { func: l.floats(&n("hc_ffn_fn.weight"), 4 * H * HC_MIX)?, base: l.floats(&n("hc_ffn_base.weight"), HC_MIX)?, scale: l.floats(&n("hc_ffn_scale.weight"), 2)? };
        let indexer = if has_indexer(b) {
            let (comp_gate, comp_gate_f32) = l.q8_or_f32(&n("indexer_compressor_gate.weight"), INDEXER_KEY, INDEXER_KEY)?;
            let (comp_value, comp_value_f32) = l.q8_or_f32(&n("indexer_compressor_value.weight"), INDEXER_KEY, INDEXER_KEY)?;
            Some(Indexer {
                attn_k: l.mat(&n("indexer.attn_k.weight"), H, INDEXER_KEY)?,
                attn_q_b: l.mat(&n("indexer.attn_q_b.weight"), QR, INDEXER_HEADS * INDEXER_KEY)?,
                k_norm: l.floats(&n("indexer.k_norm.weight"), INDEXER_KEY)?,
                proj: l.floats(&n("indexer.proj.weight"), H * INDEXER_HEADS)?,
                comp_ape: l.floats(&n("indexer_compressor_ape.weight"), INDEXER_KEY * KPOOL)?,
                comp_gate, comp_gate_f32,
                comp_norm: l.floats(&n("indexer_compressor_norm.weight"), INDEXER_KEY)?,
                comp_value, comp_value_f32,
            })
        } else { None };
        let attn = Attn {
            norm: l.floats(&n("attn_norm.weight"), H)?,
            q_a: l.mat(&n("attn_q_a.weight"), H, QR)?,
            q_a_norm: l.floats(&n("attn_q_a_norm.weight"), QR)?,
            q_b: l.mat(&n("attn_q_b.weight"), QR, heads * KEY_MLA)?,
            kv_a_mqa: l.mat(&n("attn_kv_a_mqa.weight"), H, KEY_LEN)?,
            kv_a_norm: l.floats(&n("attn_kv_a_norm.weight"), KVR)?,
            k_b: l.tiled(&n("attn_k_b.weight"), NOPE, KVR, heads)?,
            v_b: l.tiled(&n("attn_v_b.weight"), KVR, VAL_MLA, heads)?,
            gate: l.mat(&n("attn_gate.weight"), H, heads * VAL_MLA)?,
            output: l.mat(&n("attn_output.weight"), heads * VAL_MLA, H)?,
            sinks: l.floats(&n("attn_sinks.weight"), heads)?,
            post_norm: l.floats(&n("post_attention_norm.weight"), H)?,
            indexer,
        };
        let ffn_norm = l.floats(&n("ffn_norm.weight"), H)?;
        let post_ffw_norm = l.floats(&n("post_ffw_norm.weight"), H)?;
        let ffn = if b == 0 {
            Ffn::Dense {
                gate: l.mat(&n("ffn_gate.weight"), H, DENSE_FFN)?,
                up: l.mat(&n("ffn_up.weight"), H, DENSE_FFN)?,
                down: l.mat(&n("ffn_down.weight"), DENSE_FFN, H)?,
            }
        } else {
            let down_name = n("ffn_down_exps.weight");
            let gate_ty = l.g.tensor(&n("ffn_gate_exps.weight"))?.ty;
            let up_ty = l.g.tensor(&n("ffn_up_exps.weight"))?.ty;
            let down_ty = l.g.tensor(&down_name)?.ty;
            let kind: u16 = if expert_any {
                let k = any::kind([gate_ty, up_ty, down_ty].map(any::expert_own))
                    .ok_or_else(|| format!("{down_name}: routed expert types {gate_ty}/{up_ty}/{down_ty} are not supported"))?;
                if !expert_ok(gate_ty) || !expert_ok(up_ty) || !expert_ok(down_ty) { return Err(format!("{down_name}: routed expert type is not supported")); }
                k as u16
            } else {
                legacy_kind(l.g, b).ok_or_else(|| format!("{down_name}: routed expert types {gate_ty}/{up_ty}/{down_ty} are not supported"))? as u16
            };
            kinds.push(kind);
            for (which, suffix) in EXPS.iter().enumerate() {
                let name = n(&format!("ffn_{suffix}_exps.weight"));
                for e0 in (0..EXPERTS).step_by(8) {
                    l.jobs.push(Job::Experts { name: name.clone(), b, which, e0, e1: (e0 + 8).min(EXPERTS) });
                }
            }
            Ffn::Moe(Box::new(Moe {
                router: l.floats(&n("ffn_gate_inp.weight"), H * EXPERTS)?,
                bias: l.floats(&n("exp_probs_b.bias"), EXPERTS)?,
                routed_down: l.mat(&n("ffn_routed_down.weight"), H, LATENT)?,
                routed_up: l.mat(&n("ffn_routed_up.weight"), LATENT, H)?,
                shared_gate: l.mat(&n("ffn_gate_shexp.weight"), H, M)?,
                shared_up: l.mat(&n("ffn_up_shexp.weight"), H, M)?,
                shared_down: l.mat(&n("ffn_down_shexp.weight"), M, H)?,
                kind,
            }))
        };
        let engram = if engram_index(b).is_some() {
            Some(Engram {
                gate: l.floats(&n("engram_gate.weight"), H * HC)?,
                hc_scale: l.floats(&n("engram_hc_scale.weight"), H * HC)?,
                kv: l.mat(&n("engram_kv.weight"), LATENT, 5 * H)?,
                kv_b: l.floats(&n("engram_kv_b.weight"), H * 5)?,
                lookup_norm: l.floats(&n("engram_lookup_norm.weight"), ENGRAM_ROW * ENGRAM_COLS)?,
                pre_gamma: l.floats(&n("engram_pre_gamma.weight"), H)?,
            })
        } else { None };
        blocks.push(Block { hc_attn, hc_ffn, attn, ffn_norm, post_ffw_norm, ffn, engram });
    }
    let nextn = if with_nextn { Some(super::draft::load_nextn(l, &mut kinds)?) } else { None };
    let output_norm = l.floats("output_norm.weight", H)?;
    let head_hc = HeadMix { func: l.floats("output_hc_fn.weight", 4 * H * HC)?, base: l.floats("output_hc_base.weight", HC)?, scale: l.floats("output_hc_scale.weight", 1)? };
    let head = l.bf16("output.weight", H, VOCAB)?;
    Ok(Plan { blocks, head, output_norm, head_hc, kinds, nextn, expert_any })
}

/// One 32-wide BF16 block as Q8_0: an f16 scale and 32 signed bytes.
fn q8_from_bf16(src: &[u8]) -> ([u8; 32], [u8; 2]) {
    let mut v = [0f32; 32];
    let mut mx = 0f32;
    for i in 0..32 {
        let x = gguf::bf16_to_f32(u16::from_le_bytes([src[i * 2], src[i * 2 + 1]]));
        v[i] = x;
        if x.abs() > mx { mx = x.abs(); }
    }
    let sh = gguf::f32_to_f16(mx / 127.0).to_le_bytes();
    let scale = gguf::f16_to_f32(u16::from_le_bytes(sh));
    let mut q = [0u8; 32];
    if scale != 0.0 {
        let up = scale.recip();
        for i in 0..32 { q[i] = (v[i] * up).round().clamp(-127.0, 127.0) as i8 as u8; }
    }
    (q, sh)
}

/// Writes one BF16 expert matrix (`which`: 0 gate, 1 up, 2 down) as the Q8_0 `experts.rs` layout of block 42.
fn store_bf16_expert(src: &[u8], dst: *mut u8, which: usize) {
    let (h, m) = (super::sizes::H, super::sizes::M);
    let kb = h / 32;
    let w1 = 2 * m * h;
    let s1 = w1 / 16;
    let w2 = h * m;
    let s2 = w2 / 16;
    let out = unsafe { std::slice::from_raw_parts_mut(dst, w1 + s1 + w2 + s2) };
    for r in 0..m {
        for c in 0..kb {
            let at = (r * h + c * 32) * 2;
            let (q, sh) = q8_from_bf16(&src[at..at + 64]);
            let (base, block) = if which < 2 {
                (0usize, experts::place(experts::pair_row(which, r), c, kb))
            } else {
                (w1 + s1, experts::place(r, c, kb))
            };
            out[base + block * 32..base + block * 32 + 32].copy_from_slice(&q);
            let sc = if which < 2 { w1 + block * 2 } else { w1 + s1 + w2 + block * 2 };
            out[sc..sc + 2].copy_from_slice(&sh);
        }
    }
}

/// Runs the jobs in file order, so the drive sees long sequential runs. `together`: expert by expert, if they need a place only until they are whole.
pub(crate) fn run_all(g: &Gguf, mut jobs: Vec<Job>, threads: usize, store: &Store, kinds: &[u16], embed: *mut u8, together: bool) -> Result<(), String> {
    if together {
        jobs.sort_by_key(|j| if let Job::Experts { b, e0, which, .. } = j { (*b, *e0, *which) } else { (0, 0, 0) });
    } else {
        jobs.sort_by_cached_key(|j| {
            let t = g.tensor(job_name(j)).unwrap();
            let from = match j {
                Job::Q8 { from, .. } | Job::Rows { from, .. } | Job::Bf16 { from, .. } | Job::Embed { from, .. } => *from,
                Job::Tiled { head, to, .. } | Job::TiledRaw { head, to, .. } | Job::TiledBf16 { head, to, .. } => *head * to.n * to.k,
                Job::Head { from, k, .. } => *from * *k,
                Job::Experts { b, which, e0, .. } => {
                    let _ = (b, which);
                    *e0 * super::sizes::H * super::sizes::M
                }
            };
            (t.file, t.off, from)
        });
    }
    let (next, err, em) = (AtomicUsize::new(0), Mutex::new(None), embed as usize);
    std::thread::scope(|sc| for _ in 0..threads {
        sc.spawn(|| {
            crate::hip::bind_thread();
            let s = Stream::new();
            let stage = crate::hip::host_alloc(STAGE, false);
            let mut buf = Aligned::new();
            while let Some(j) = jobs.get(next.fetch_add(1, Relaxed)) {
                if let Err(e) = run(g, j, &mut buf, stage, &s, store, kinds, em as *mut u8) { *err.lock().unwrap() = Some(e); break; }
            }
            s.sync();
            crate::hip::host_free(stage);
        });
    });
    match err.into_inner().unwrap() { Some(e) => Err(e), None => Ok(()) }
}

#[allow(clippy::too_many_arguments)]
fn run(g: &Gguf, j: &Job, buf: &mut Aligned, stage: *mut u8, s: &Stream, store: &Store, kinds: &[u16], embed: *mut u8) -> Result<(), String> {
    match j {
        Job::Q8 { name, from, rows, to } => {
            let t = g.tensor(name)?;
            let k = to.k;
            let d = g.read(t, from * k, rows * k, buf)?;
            let nb = k / 32;
            let sc = unsafe { stage.add(rows * k) };
            for r in 0..*rows {
                for b in 0..nb {
                    let x = &d[(r * nb + b) * 34..];
                    unsafe {
                        std::ptr::copy_nonoverlapping(x.as_ptr(), sc.add((r * nb + b) * 2), 2);
                        std::ptr::copy_nonoverlapping(x.as_ptr().add(2), stage.add((r * nb + b) * 32), 32);
                    }
                }
            }
            s.copy_h2d(to.w + ((*from) * k) as Ptr, stage, rows * k);
            s.copy_h2d(to.s + ((*from) * k / 16) as Ptr, sc, rows * k / 16);
            s.sync();
        }
        Job::Rows { name, from, rows, to, n, ty } => {
            let t = g.tensor(name)?;
            let k = t.dims[0];
            let d = g.read(t, from * k, rows * k, buf)?;
            if matches!(*ty, gguf::BF16 | gguf::F16) {
                unsafe { std::ptr::copy_nonoverlapping(d.as_ptr(), stage, d.len()) };
                s.copy_h2d(*to + ((*from) * k * 2) as Ptr, stage, d.len());
                s.sync();
            } else {
                let part = kq::parts_in(*ty, stage, rows * k);
                for (i, b) in d.chunks_exact(kq::bytes(t.ty)).enumerate() {
                    unsafe { kq::store(*ty, &kq::read(t.ty, b), part, i, |c| i * 8 + c) };
                }
                let (all, first) = (n * k, from * k);
                let upper = match kq::upper(*ty, 32) { 0 => 0, u => 32 / u };
                for (i, (at, per)) in [(0usize, 2usize), (kq::sc_at(all), 16), (kq::sup_at(all), 64), (kq::ext_of(*ty, all), upper)].into_iter().enumerate() {
                    if per != 0 { s.copy_h2d(*to + (at + first / per) as Ptr, part[i], rows * k / per); }
                }
                s.sync();
            }
        }
        Job::Tiled { name, head, to } => {
            let t = g.tensor(name)?;
            let (k, n, kb) = (to.k, to.n, to.k / 32);
            let d = g.read(t, head * n * k, n * k, buf)?;
            let sc = unsafe { stage.add(n * k) };
            if t.ty != gguf::Q8_0 { // shorter ones with the same structure, see `like_q8`
                for (i, b) in d.chunks_exact(kq::bytes(t.ty)).enumerate() {
                    let b = kq::read(t.ty, b);
                    for c in 0..8 {
                        let q = super::experts::place((i * 8 + c) / kb, (i * 8 + c) % kb, kb);
                        let v: [i8; 32] = std::array::from_fn(|j| { let x = b.q[c * 32 + j] as i8; match t.ty { gguf::Q5_0 => x - 16, gguf::IQ4_NL => kq::STEPS[x as usize], _ => x - 8 } });
                        unsafe {
                            std::ptr::copy_nonoverlapping(b.sc[c].as_ptr(), sc.add(q * 2), 2);
                            std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, stage.add(q * 32), 32);
                        }
                    }
                }
            } else { for r in 0..n {
                for c in 0..kb {
                    let x = &d[(r * kb + c) * 34..];
                    let q = super::experts::place(r, c, kb);
                    unsafe {
                        std::ptr::copy_nonoverlapping(x.as_ptr(), sc.add(q * 2), 2);
                        std::ptr::copy_nonoverlapping(x.as_ptr().add(2), stage.add(q * 32), 32);
                    }
                }
            } }
            s.copy_h2d(to.w + (head * n * k) as Ptr, stage, n * k);
            s.copy_h2d(to.s + (head * n * k / 16) as Ptr, sc, n * k / 16);
            s.sync();
        }
        Job::TiledRaw { name, head, to } => {
            let t = g.tensor(name)?;
            let (k, n) = (to.k, to.n);
            let d = g.read(t, head * n * k, n * k, buf)?;
            let wide = if to.fmt == TILED_F32 { 4 } else { 2 };
            let open: Vec<u8> = if wide == 4 { d.chunks_exact(kq::bytes(t.ty)).flat_map(|b| kq::values(t.ty, b)).flat_map(|v| v.to_le_bytes()).collect() } else { vec![] };
            for (i, c) in (if wide == 4 { &open[..] } else { d }).chunks(STAGE).enumerate() {
                unsafe { std::ptr::copy_nonoverlapping(c.as_ptr(), stage, c.len()) };
                s.copy_h2d(to.w + ((*head) * n * k * wide + i * STAGE) as Ptr, stage, c.len());
                s.sync();
            }
        }
        Job::Bf16 { name, from, rows, to, src_k, col } => {
            let t = g.tensor(name)?;
            let d = g.read(t, from * src_k, rows * src_k, buf)?;
            let (w, sc) = unsafe { (std::slice::from_raw_parts_mut(stage, rows * to.k), std::slice::from_raw_parts_mut(stage.add(rows * to.k), rows * to.k / 16)) };
            for r in 0..*rows {
                let row = &d[(r * src_k + col) * 2..][..to.k * 2];
                for (c, chunk) in row.chunks_exact(64).enumerate() {
                    let (q, sh) = q8_from_bf16(chunk);
                    w[r * to.k + c * 32..r * to.k + c * 32 + 32].copy_from_slice(&q);
                    sc[(r * to.k / 32 + c) * 2..(r * to.k / 32 + c) * 2 + 2].copy_from_slice(&sh);
                }
            }
            s.copy_h2d(to.w + ((*from) * to.k) as Ptr, stage, rows * to.k);
            s.copy_h2d(to.s + ((*from) * to.k / 16) as Ptr, unsafe { stage.add(rows * to.k) }, rows * to.k / 16);
            s.sync();
        }
        Job::TiledBf16 { name, head, to } => {
            let t = g.tensor(name)?;
            let (k, n, kb) = (to.k, to.n, to.k / 32);
            let d = g.read(t, head * n * k, n * k, buf)?;
            let (w, sc) = unsafe { (std::slice::from_raw_parts_mut(stage, n * k), std::slice::from_raw_parts_mut(stage.add(n * k), n * k / 16)) };
            for r in 0..n {
                let row = &d[r * k * 2..][..k * 2];
                for (c, chunk) in row.chunks_exact(64).enumerate() {
                    let (q, sh) = q8_from_bf16(chunk);
                    let qat = experts::place(r, c, kb);
                    w[qat * 32..qat * 32 + 32].copy_from_slice(&q);
                    sc[qat * 2..qat * 2 + 2].copy_from_slice(&sh);
                }
            }
            s.copy_h2d(to.w + (head * n * k) as Ptr, stage, n * k);
            s.copy_h2d(to.s + (head * n * k / 16) as Ptr, unsafe { stage.add(n * k) }, n * k / 16);
            s.sync();
        }
        Job::Head { name, from, rows, to, k } => {
            let t = g.tensor(name)?;
            let d = g.read(t, from * k, rows * k, buf)?;
            for (i, c) in d.chunks(STAGE).enumerate() {
                unsafe { std::ptr::copy_nonoverlapping(c.as_ptr(), stage, c.len()) };
                s.copy_h2d(*to + ((from * k * 2 + i * STAGE) as Ptr), stage, c.len());
                s.sync();
            }
        }
        Job::Embed { from, rows } => {
            let t = g.tensor("token_embd.weight")?;
            let d = g.read(t, from * H, rows * H, buf)?;
            if t.ty == gguf::Q8_0 {
                unsafe { std::ptr::copy_nonoverlapping(d.as_ptr(), embed.add(from * H / 32 * 34), d.len()) };
            } else if matches!(t.ty, gguf::BF16 | gguf::F16) {
                unsafe { std::ptr::copy_nonoverlapping(d.as_ptr(), embed.add(from * H * 2), d.len()) };
            } else {
                let ty = any::own(t.ty);
                let part = kq::parts_in(ty, embed, VOCAB * H);
                for (i, b) in d.chunks_exact(kq::bytes(t.ty)).enumerate() {
                    let i = from * H / 256 + i;
                    unsafe { kq::store(ty, &kq::read(t.ty, b), part, i, |c| i * 8 + c) };
                }
            }
        }
        Job::Experts { name, b, which, e0, e1 } => {
            let n = super::sizes::H * super::sizes::M;
            let t = g.tensor(name)?;
            let d = g.read(t, e0 * n, (e1 - e0) * n, buf)?;
            let kind = kinds[b - MOE_START];
            if kind == NEXTN_KIND {
                for (i, x) in d.chunks_exact(n * 2).enumerate() {
                    let id = (b - MOE_START) * EXPERTS + e0 + i;
                    store_bf16_expert(x, store.load_to(id), *which);
                }
            } else if Model::is_any_kind(kind) {
                let k = kind as usize;
                let ty = any::types(k)[*which];
                for (i, x) in d.chunks_exact(t.bytes_of(256)).enumerate() {
                    let (e, pos) = (e0 + i * 256 / n, i * 256 % n);
                    let id = (b - MOE_START) * EXPERTS + e;
                    let to = any::parts_of(store.load_to(id), k, *which);
                    unsafe { kq::put(t.ty, ty, x, to, pos / 256, |j| any::seat(*which, pos + j * 32)) };
                }
            } else {
                for (i, x) in d.chunks_exact(t.bytes_of(256)).enumerate() {
                    let (e, pos) = (e0 + i * 256 / n, i * 256 % n);
                    let id = (b - MOE_START) * EXPERTS + e;
                    let to = kq::parts_of(store.load_to(id), std::ptr::null_mut(), kind as usize, *which == 2);
                    let block = kq::read(t.ty, x);
                    unsafe { kq::store(t.ty, &block, to, kq::pair(*which, pos), |j| kq::seat(*which, pos + j * 32)) };
                }
            }
            for e in *e0..*e1 {
                let size = if kind == NEXTN_KIND { experts::SLOT } else if Model::is_any_kind(kind) { any::used(kind as usize) } else { kq::used(kind as usize) };
                store.loaded((b - MOE_START) * EXPERTS + e, size, stage, s);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Gguf;
    use std::path::PathBuf;

    fn push(list: &mut Vec<Tensor>, name: String, ty: u32, dims: &[usize], file: usize) {
        list.push(Tensor { name, ty, dims: dims.to_vec(), file, off: 0 });
    }
    fn synthetic_down(b: usize) -> u32 { if (1..=19).contains(&b) { gguf::Q6_K } else { gguf::Q4_K } }

    /// A Gguf with all metadata and all 1416 tensors of the real two-shard model, without any file.
    pub(crate) fn valid() -> Gguf {
        let mut g = Gguf::listed(vec![]);
        let m = &mut g.meta;
        m.insert("general.architecture".into(), gguf::Value::Str(b"hy_v4_flash".to_vec()));
        for (k, v) in [
            ("block_count", ALL_BLOCKS as i64), ("embedding_length", H as i64), ("vocab_size", VOCAB as i64),
            ("context_length", 1_048_576), ("leading_dense_block_count", 1), ("nextn_predict_layers", 1),
            ("feed_forward_length", DENSE_FFN as i64), ("expert_count", EXPERTS as i64), ("expert_used_count", KX as i64),
            ("expert_feed_forward_length", M as i64), ("expert_latent_length", LATENT as i64), ("expert_shared_count", SHARED as i64),
            ("expert_gating_func", 2), ("attention.head_count_kv", 1), ("attention.key_length", KEY_LEN as i64),
            ("attention.key_length_mla", KEY_MLA as i64), ("attention.value_length", 512), ("attention.value_length_mla", VAL_MLA as i64),
            ("attention.q_lora_rank", QR as i64), ("attention.kv_lora_rank", KVR as i64), ("attention.sliding_window", SWA as i64),
            ("attention.indexer.head_count", INDEXER_HEADS as i64), ("attention.indexer.key_length", INDEXER_KEY as i64),
            ("attention.indexer.kpool", KPOOL as i64), ("attention.indexer.top_k", TOP_K as i64),
            ("rope.dimension_count", ROT as i64), ("hyper_connection.count", HC as i64),
            ("embedding_length_per_layer_input", ENGRAM_ROW as i64), ("ple.ngram_size", ENGRAM_NGRAM as i64),
            ("ple.heads_per_ngram", ENGRAM_HEADS as i64), ("engram.pad_token_id", ENGRAM_PAD_ID as i64),
        ] { m.insert(key(k), gguf::Value::Int(v)); }
        for (k, v) in [
            ("attention.layer_norm_rms_epsilon", NORM_EPS), ("rope.freq_base", ROPE_BASE), ("rope.freq_base_swa", ROPE_BASE_SWA),
            ("hyper_connection.epsilon", HC_EPS), ("hyper_connection.magnitude", HC_MAG), ("expert_weights_scale", EXPERT_SCALE),
        ] { m.insert(key(k), gguf::Value::Float(v)); }
        m.insert(key("expert_weights_norm"), gguf::Value::Int(1));
        m.insert(key("attention.indexer.kpool_select_tail"), gguf::Value::Int(1));
        m.insert(key("attention.head_count"), gguf::Value::Ints((0..ALL_BLOCKS).map(|il| head_count(il) as i64).collect()));
        m.insert(key("attention.sliding_window_pattern"), gguf::Value::Ints((0..ALL_BLOCKS).map(|il| is_swa(il) as i64).collect()));
        m.insert(key("attention.indexer.types"), gguf::Value::Ints((0..BLOCKS).map(|il| has_indexer(il) as i64).collect()));
        m.insert(key("swiglu_clamp_exp"), gguf::Value::Floats(vec![CLAMP; ALL_BLOCKS]));
        m.insert(key("ple.layers"), gguf::Value::Ints(ENGRAM_LAYERS.iter().map(|&x| x as i64).collect()));
        m.insert(key("ple.layer_multipliers"), gguf::Value::Ints(vec![1; ENGRAM_MODULES * ENGRAM_NGRAM]));
        // The real 64 sizes and cumulative offsets.
        // Make the sizes sum to ENGRAM_ROWS exactly.
        let mut sizes: Vec<i64> = (0..ENGRAM_MODULES * ENGRAM_COLS).map(|i| 10_000_000 + i as i64 * 17).collect();
        let sum: i64 = sizes.iter().sum();
        sizes[63] += ENGRAM_ROWS as i64 - sum;
        m.insert(key("ple.head_vocab_sizes"), gguf::Value::Ints(sizes.clone()));
        m.insert(key("ple.head_offsets"), gguf::Value::Ints(sizes.iter().scan(0i64, |at, &s| { let o = *at; *at += s; Some(o) }).collect()));
        m.insert(key("engram.token_map"), gguf::Value::Ints((0..VOCAB as i64).collect()));

        let mut list: Vec<Tensor> = vec![];
        // top-level
        push(&mut list, "output.weight".into(), gguf::BF16, &[H, VOCAB], 0);
        push(&mut list, "output_hc_base.weight".into(), gguf::F32, &[HC], 0);
        push(&mut list, "output_hc_fn.weight".into(), gguf::F32, &[4 * H, HC], 0);
        push(&mut list, "output_hc_scale.weight".into(), gguf::F32, &[1], 0);
        push(&mut list, "output_norm.weight".into(), gguf::F32, &[H], 0);
        push(&mut list, "token_embd.weight".into(), gguf::Q8_0, &[H, VOCAB], 0);
        push(&mut list, "per_layer_token_embd.weight".into(), gguf::F8, &[ENGRAM_ROW, ENGRAM_ROWS], 1);
        for b in 0..BLOCKS {
            let n = |s: &str| format!("blk.{b}.{s}");
            let heads = head_count(b);
            push(&mut list, n("attn_norm.weight"), gguf::F32, &[H], 0);
            push(&mut list, n("post_attention_norm.weight"), gguf::F32, &[H], 0);
            push(&mut list, n("post_ffw_norm.weight"), gguf::F32, &[H], 0);
            push(&mut list, n("ffn_norm.weight"), gguf::F32, &[H], 0);
            for what in ["attn", "ffn"] {
                push(&mut list, n(&format!("hc_{what}_fn.weight")), gguf::F32, &[4 * H, HC_MIX], 0);
                push(&mut list, n(&format!("hc_{what}_base.weight")), gguf::F32, &[HC_MIX], 0);
                push(&mut list, n(&format!("hc_{what}_scale.weight")), gguf::F32, &[2], 0);
            }
            push(&mut list, n("attn_q_a.weight"), gguf::Q8_0, &[H, QR], 0);
            push(&mut list, n("attn_q_a_norm.weight"), gguf::F32, &[QR], 0);
            push(&mut list, n("attn_q_b.weight"), gguf::Q8_0, &[QR, heads * KEY_MLA], 0);
            push(&mut list, n("attn_kv_a_mqa.weight"), gguf::Q8_0, &[H, KEY_LEN], 0);
            push(&mut list, n("attn_kv_a_norm.weight"), gguf::F32, &[KVR], 0);
            push(&mut list, n("attn_k_b.weight"), gguf::Q8_0, &[NOPE, KVR, heads], 0);
            push(&mut list, n("attn_v_b.weight"), gguf::Q8_0, &[KVR, VAL_MLA, heads], 0);
            push(&mut list, n("attn_gate.weight"), gguf::Q8_0, &[H, heads * VAL_MLA], 0);
            push(&mut list, n("attn_output.weight"), gguf::Q8_0, &[heads * VAL_MLA, H], 0);
            push(&mut list, n("attn_sinks.weight"), gguf::F32, &[heads], 0);
            if has_indexer(b) {
                push(&mut list, n("indexer.attn_k.weight"), gguf::Q8_0, &[H, INDEXER_KEY], 0);
                push(&mut list, n("indexer.attn_q_b.weight"), gguf::Q8_0, &[QR, INDEXER_HEADS * INDEXER_KEY], 0);
                push(&mut list, n("indexer.k_norm.weight"), gguf::F32, &[INDEXER_KEY], 0);
                push(&mut list, n("indexer.proj.weight"), gguf::F32, &[H, INDEXER_HEADS], 0);
                push(&mut list, n("indexer_compressor_ape.weight"), gguf::F32, &[INDEXER_KEY, KPOOL], 0);
                push(&mut list, n("indexer_compressor_gate.weight"), gguf::Q8_0, &[INDEXER_KEY, INDEXER_KEY], 0);
                push(&mut list, n("indexer_compressor_norm.weight"), gguf::F32, &[INDEXER_KEY], 0);
                push(&mut list, n("indexer_compressor_value.weight"), gguf::Q8_0, &[INDEXER_KEY, INDEXER_KEY], 0);
            }
            if engram_index(b).is_some() {
                push(&mut list, n("engram_gate.weight"), gguf::F32, &[H, HC], 0);
                push(&mut list, n("engram_hc_scale.weight"), gguf::F32, &[H, HC], 0);
                push(&mut list, n("engram_kv.weight"), gguf::Q8_0, &[LATENT, 5 * H], 0);
                push(&mut list, n("engram_kv_b.weight"), gguf::F32, &[H, 5], 0);
                push(&mut list, n("engram_lookup_norm.weight"), gguf::F32, &[ENGRAM_ROW, ENGRAM_COLS], 0);
                push(&mut list, n("engram_pre_gamma.weight"), gguf::F32, &[H], 0);
            }
            if b == 0 {
                push(&mut list, n("ffn_gate.weight"), gguf::Q8_0, &[H, DENSE_FFN], 0);
                push(&mut list, n("ffn_up.weight"), gguf::Q8_0, &[H, DENSE_FFN], 0);
                push(&mut list, n("ffn_down.weight"), gguf::Q8_0, &[DENSE_FFN, H], 0);
            } else {
                push(&mut list, n("ffn_gate_inp.weight"), gguf::F32, &[H, EXPERTS], 0);
                push(&mut list, format!("blk.{b}.exp_probs_b.bias"), gguf::F32, &[EXPERTS], 0);
                push(&mut list, n("ffn_routed_down.weight"), gguf::Q8_0, &[H, LATENT], 0);
                push(&mut list, n("ffn_routed_up.weight"), gguf::Q8_0, &[LATENT, H], 0);
                push(&mut list, n("ffn_gate_shexp.weight"), gguf::Q8_0, &[H, M], 0);
                push(&mut list, n("ffn_up_shexp.weight"), gguf::Q8_0, &[H, M], 0);
                push(&mut list, n("ffn_down_shexp.weight"), gguf::Q8_0, &[M, H], 0);
                push(&mut list, n("ffn_gate_exps.weight"), gguf::Q4_K, &[LATENT, M, EXPERTS], 0);
                push(&mut list, n("ffn_up_exps.weight"), gguf::Q4_K, &[LATENT, M, EXPERTS], 0);
                push(&mut list, n("ffn_down_exps.weight"), synthetic_down(b), &[M, LATENT, EXPERTS], 0);
            }
        }
        // block 42: nextn, BF16 matrices and F32 norms; no hc mixers
        {
            let b = NEXTN;
            let n = |s: &str| format!("blk.{b}.{s}");
            let heads = HEADS_SPARSE;
            let bf = gguf::BF16;
            let f32 = gguf::F32;
            push(&mut list, n("attn_norm.weight"), f32, &[H], 0);
            push(&mut list, n("attn_q_a.weight"), bf, &[H, QR], 0);
            push(&mut list, n("attn_q_a_norm.weight"), f32, &[QR], 0);
            push(&mut list, n("attn_q_b.weight"), bf, &[QR, heads * KEY_MLA], 0);
            push(&mut list, n("attn_kv_a_mqa.weight"), bf, &[H, KEY_LEN], 0);
            push(&mut list, n("attn_kv_a_norm.weight"), f32, &[KVR], 0);
            push(&mut list, n("attn_k_b.weight"), bf, &[NOPE, KVR, heads], 0);
            push(&mut list, n("attn_v_b.weight"), bf, &[KVR, VAL_MLA, heads], 0);
            push(&mut list, n("attn_gate.weight"), bf, &[H, heads * VAL_MLA], 0);
            push(&mut list, n("attn_output.weight"), bf, &[heads * VAL_MLA, H], 0);
            push(&mut list, n("attn_sinks.weight"), f32, &[heads], 0);
            push(&mut list, n("post_attention_norm.weight"), f32, &[H], 0);
            push(&mut list, n("ffn_norm.weight"), f32, &[H], 0);
            push(&mut list, n("ffn_gate_inp.weight"), f32, &[H, EXPERTS], 0);
            push(&mut list, format!("blk.{b}.exp_probs_b.bias"), f32, &[EXPERTS], 0);
            push(&mut list, n("ffn_routed_down.weight"), bf, &[H, LATENT], 0);
            push(&mut list, n("ffn_routed_up.weight"), bf, &[LATENT, H], 0);
            push(&mut list, n("ffn_gate_shexp.weight"), bf, &[H, M], 0);
            push(&mut list, n("ffn_up_shexp.weight"), bf, &[H, M], 0);
            push(&mut list, n("ffn_down_shexp.weight"), bf, &[M, H], 0);
            push(&mut list, n("ffn_gate_exps.weight"), bf, &[LATENT, M, EXPERTS], 0);
            push(&mut list, n("ffn_up_exps.weight"), bf, &[LATENT, M, EXPERTS], 0);
            push(&mut list, n("ffn_down_exps.weight"), bf, &[M, LATENT, EXPERTS], 0);
            push(&mut list, n("post_ffw_norm.weight"), f32, &[H], 0);
            push(&mut list, n("indexer.attn_k.weight"), bf, &[H, INDEXER_KEY], 0);
            push(&mut list, n("indexer.attn_q_b.weight"), bf, &[QR, INDEXER_HEADS * INDEXER_KEY], 0);
            push(&mut list, n("indexer.k_norm.weight"), f32, &[INDEXER_KEY], 0);
            push(&mut list, n("indexer.proj.weight"), bf, &[H, INDEXER_HEADS], 0);
            push(&mut list, n("indexer_compressor_ape.weight"), f32, &[INDEXER_KEY, KPOOL], 0);
            push(&mut list, n("indexer_compressor_gate.weight"), bf, &[INDEXER_KEY, INDEXER_KEY], 0);
            push(&mut list, n("indexer_compressor_norm.weight"), f32, &[INDEXER_KEY], 0);
            push(&mut list, n("indexer_compressor_value.weight"), bf, &[INDEXER_KEY, INDEXER_KEY], 0);
            push(&mut list, "blk.42.nextn.eh_proj.weight".into(), bf, &[2 * H, H], 0);
            push(&mut list, "blk.42.nextn.enorm.weight".into(), f32, &[H], 0);
            push(&mut list, "blk.42.nextn.hnorm.weight".into(), f32, &[H], 0);
            push(&mut list, "blk.42.nextn.shared_head_norm.weight".into(), f32, &[H], 0);
        }
        let mut next = [0u64; 2];
        for t in &mut list {
            next[t.file] = next[t.file].next_multiple_of(32);
            t.off = next[t.file];
            next[t.file] += t.try_bytes_of(t.count()).unwrap() as u64;
        }
        g.tensors = list.into_iter().map(|t| (t.name.clone(), t)).collect();
        g.paths = vec![PathBuf::from("hy4-shard-1.gguf"), PathBuf::from("hy4-shard-2.gguf")];
        g
    }

    #[test] fn accepts_the_geometry_and_tensors() {
        let g = valid();
        assert_eq!(g.tensors.len(), 1416);
        assert!(Model::check(&g).is_ok());
    }
    #[test] fn rejects_a_wrong_architecture_or_geometry() {
        let mut g = valid();
        g.meta.insert("general.architecture".into(), gguf::Value::Str(b"qwen4exp".to_vec()));
        assert!(Model::check(&g).is_err());
        for (k, v) in [("hy_v4_flash.block_count", 42i64), ("hy_v4_flash.embedding_length", 2048), ("hy_v4_flash.expert_used_count", 8)] {
            let mut g = valid();
            g.meta.insert(k.into(), gguf::Value::Int(v));
            assert!(Model::check(&g).is_err(), "{k}");
        }
        let mut g = valid();
        g.meta.insert(key("expert_weights_norm"), gguf::Value::Int(0));
        assert!(Model::check(&g).is_err());
        let mut g = valid();
        g.meta.insert(key("attention.indexer.kpool_select_tail"), gguf::Value::Int(0));
        assert!(Model::check(&g).is_err());
        let mut g = valid();
        g.meta.insert(key("expert_weights_scale"), gguf::Value::Float(1.0));
        assert!(Model::check(&g).is_err());
        let mut g = valid();
        g.meta.insert(key("attention.layer_norm_rms_epsilon"), gguf::Value::Float(1e-6));
        assert!(Model::check(&g).is_err());
    }
    #[test] fn rope_sections_are_optional_but_validated() {
        let mut g = valid();
        assert!(Model::check(&g).is_ok()); // the released text GGUF has no dimension_sections key
        g.meta.insert(key("rope.dimension_sections"), gguf::Value::Ints(ROPE_SECTIONS.to_vec()));
        assert!(Model::check(&g).is_ok());
        if let Some(gguf::Value::Ints(v)) = g.meta.get_mut(&key("rope.dimension_sections")) { v[1] = 12; }
        assert!(Model::check(&g).is_err());
        g.meta.insert(key("rope.dimension_sections"), gguf::Value::Ints(vec![12, 10, 10]));
        assert!(Model::check(&g).is_err());
    }
    #[test] fn rejects_wrong_per_layer_arrays() {
        let mut g = valid();
        if let Some(gguf::Value::Ints(v)) = g.meta.get_mut(&key("attention.head_count")) { v[2] = 32; }
        assert!(Model::check(&g).is_err());
        let mut g = valid();
        if let Some(gguf::Value::Ints(v)) = g.meta.get_mut(&key("attention.sliding_window_pattern")) { v[2] = 0; }
        assert!(Model::check(&g).is_err());
        let mut g = valid();
        if let Some(gguf::Value::Ints(v)) = g.meta.get_mut(&key("attention.indexer.types")) { v[0] = 0; }
        assert!(Model::check(&g).is_err());
        let mut g = valid();
        if let Some(gguf::Value::Floats(v)) = g.meta.get_mut(&key("swiglu_clamp_exp")) { v[0] = 9.0; }
        assert!(Model::check(&g).is_err());
        let mut g = valid();
        if let Some(gguf::Value::Ints(v)) = g.meta.get_mut(&key("attention.head_count")) { v.pop(); }
        assert!(Model::check(&g).is_err());
    }
    #[test] fn rejects_wrong_engram_metadata() {
        let mut g = valid();
        if let Some(gguf::Value::Ints(v)) = g.meta.get_mut(&key("ple.layers")) { v[0] = 2; }
        assert!(Model::check(&g).is_err());
        let mut g = valid();
        if let Some(gguf::Value::Ints(v)) = g.meta.get_mut(&key("ple.layer_multipliers")) { v.pop(); }
        assert!(Model::check(&g).is_err());
        let mut g = valid();
        if let Some(gguf::Value::Ints(v)) = g.meta.get_mut(&key("ple.head_vocab_sizes")) { v[0] -= 1; }
        assert!(Model::check(&g).is_err());
        let mut g = valid();
        if let Some(gguf::Value::Ints(v)) = g.meta.get_mut(&key("ple.head_offsets")) { v[1] += 1; }
        assert!(Model::check(&g).is_err());
        let mut g = valid();
        g.meta.insert(key("engram.pad_token_id"), gguf::Value::Int(VOCAB as i64));
        assert!(Model::check(&g).is_err());
        let mut g = valid();
        if let Some(gguf::Value::Ints(v)) = g.meta.get_mut(&key("engram.token_map")) { v.pop(); }
        assert!(Model::check(&g).is_err());
    }
    #[test] fn rejects_bad_tensors_offsets_and_shards() {
        // wrong table row count
        let mut g = valid();
        g.tensors.get_mut("per_layer_token_embd.weight").unwrap().dims = vec![ENGRAM_ROW, ENGRAM_ROWS - 1];
        assert!(Model::check(&g).is_err());
        // wrong type of a dense matrix
        let mut g = valid();
        g.tensors.get_mut("blk.0.attn_q_a.weight").unwrap().ty = gguf::F32;
        assert!(Model::check(&g).is_err());
        // wrong dims of a routed expert
        let mut g = valid();
        g.tensors.get_mut("blk.1.ffn_gate_exps.weight").unwrap().dims = vec![M, LATENT, EXPERTS - 1];
        assert!(Model::check(&g).is_err());
        // unsupported down type
        let mut g = valid();
        g.tensors.get_mut("blk.1.ffn_down_exps.weight").unwrap().ty = gguf::F32;
        assert!(Model::check(&g).is_err());
        // missing nextn tensor
        let mut g = valid();
        g.tensors.remove("blk.42.nextn.eh_proj.weight");
        assert!(Model::check(&g).is_ok() && super::super::draft::check_nextn(&g).is_err()); // only --draft on needs it
        // overlapping offsets
        let mut g = valid();
        let a = g.tensors.get("blk.0.attn_q_a.weight").unwrap().off;
        g.tensors.get_mut("blk.0.attn_q_a_norm.weight").unwrap().off = a;
        assert!(Model::check(&g).is_err());
        // wrong shard count
        let mut g = valid();
        g.paths.pop();
        assert!(Model::check(&g).is_err());
    }
    #[test] fn plan_does_not_touch_nextn() {
        let g = valid();
        let mut l = Loader::new(&g, true);
        let p = plan(&mut l, false).unwrap();
        assert_eq!(p.blocks.len(), BLOCKS);
        assert_eq!(p.kinds.len(), MOE_COUNT);
        assert!(p.nextn.is_none());
        assert!(l.jobs.iter().all(|j| !job_name(j).starts_with("blk.42.") && !job_name(j).starts_with("nextn.")));
        assert!(l.jobs.iter().any(|j| matches!(j, Job::Tiled { .. })));
        assert!(l.jobs.iter().any(|j| matches!(j, Job::Q8 { .. })));
        assert!(l.jobs.iter().any(|j| matches!(j, Job::Experts { .. })));
        assert!(l.v.total > 0);
        // classes scale with the two routed expert kinds
        let sizes = Sizes::of(&p.kinds.iter().map(|&k| kq::used(k as usize)).collect::<Vec<_>>());
        assert_eq!(sizes.1.classes(), 2);
        assert!(sizes.1.large() > sizes.1.of_class(0));
    }
    #[test] fn nextn_loads_only_when_asked_and_costs_memory() {
        let g = valid();
        let mut off = Loader::new(&g, true);
        let p0 = plan(&mut off, false).unwrap();
        let mut on = Loader::new(&g, true);
        let p1 = plan(&mut on, true).unwrap();
        assert_eq!(p0.kinds.len(), MOE_COUNT);
        assert_eq!(p1.kinds.len(), MOE_COUNT + 1);
        assert_eq!(p1.kinds[MOE_COUNT], NEXTN_KIND);
        assert!(p1.nextn.is_some());
        assert!(on.jobs.iter().any(|j| job_name(j) == "blk.42.nextn.eh_proj.weight"));
        assert!(on.jobs.iter().any(|j| job_name(j) == "blk.42.ffn_gate_exps.weight"));
        assert!(on.jobs.iter().any(|j| job_name(j) == "blk.42.attn_k_b.weight"));
        assert!(on.jobs.iter().filter(|j| job_name(j).starts_with("blk.42.") || job_name(j).starts_with("nextn.")).all(|j| match j { Job::Experts { b, .. } => *b == NEXTN && job_name(j).starts_with("blk.42.ffn_"), _ => job_name(j).starts_with("blk.42.") }));
        assert!(on.v.total > off.v.total);
        let layers: Vec<usize> = p1.kinds.iter().map(|&k| if k == NEXTN_KIND { experts::SLOT } else { kq::used(k as usize) }).collect();
        let sizes = Sizes::of(&layers);
        assert_eq!(sizes.1.classes(), 3);
        assert!(off.jobs.iter().all(|j| !job_name(j).starts_with("blk.42.") && !job_name(j).starts_with("nextn.")));
    }
    #[test] fn nextn_bf16_experts_use_the_q8_layout() {
        let (h, m) = (crate::hy4::sizes::H, crate::hy4::sizes::M);
        let n = h * m;
        let mut seed = 0x1234_5678u32;
        let mut next = move || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); ((seed >> 8) as f32 / 8388608.0) - 1.0 };
        let enc = |s: &mut dyn FnMut() -> f32| -> Vec<u8> { (0..n).flat_map(|_| ((s().to_bits() >> 16) as u16).to_le_bytes()).collect() };
        let src = [enc(&mut next), enc(&mut next), enc(&mut next)];
        let mut dst = vec![0u8; experts::SLOT];
        for which in 0..3 { store_bf16_expert(&src[which], dst.as_mut_ptr(), which); }
        let kb = h / 32;
        let w1 = 2 * m * h;
        let s1 = w1 / 16;
        let w2 = h * m;
        let wb = |i: usize, c: usize, which: usize| -> (Vec<u8>, [u8; 2]) {
            let at = (i * h + c * 32) * 2;
            let (q, sh) = q8_from_bf16(&src[which][at..at + 64]);
            (q.to_vec(), sh)
        };
        for which in 0..3 {
            for &(r, c) in &[(0usize, 0usize), (1, 1), (17, 7), (255, 47), (m - 1, kb - 1)] {
                let (q, sh) = wb(r, c, which);
                let (row, base, sc_base) = if which < 2 { (experts::pair_row(which, r), 0, w1) } else { (r, w1 + s1, w1 + s1 + w2) };
                let block = experts::place(row, c, kb);
                assert_eq!(&dst[base + block * 32..base + block * 32 + 32], q.as_slice(), "which {which} r {r} c {c}");
                assert_eq!(&dst[sc_base + block * 2..sc_base + block * 2 + 2], &sh, "scale which {which} r {r} c {c}");
            }
        }
    }
    #[test]
    fn unlocked_store_has_free_places_and_no_locks() {
        let st = Store::sized_unlocked(Sizes::one(4096), vec![0; 8], 4, 3, vec![0; 8], true).unwrap();
        assert_eq!(st.locked, 0);
        assert_eq!(st.places, 4);
        let (p, ptr, locked) = st.take(0).expect("a free place for an SSD fetch");
        assert!(!locked && !ptr.is_null());
        st.give_back(0, p);
        let (p, _, _) = st.take(0).unwrap();
        st.begin(0, p, 3);
        assert!(st.coming(0) && !st.has(0));
        for _ in 0..3 { st.loaded(0, 8, std::ptr::null_mut(), &Stream::nowhere()); }
        assert!(st.has(0) && !st.coming(0));
    }

    #[test] #[ignore]
    fn real_file() {
        let path = PathBuf::from(std::env::var("PYROCLAST_HY4_FILE").expect("PYROCLAST_HY4_FILE is not set"));
        let g = Gguf::open(&path).unwrap();
        Model::check(&g).unwrap();
        assert_eq!(g.paths.len(), 2);
        assert_eq!(g.tensors.len(), 1416);
        let table = Table::load(&g).unwrap();
        assert_eq!(table.rows, ENGRAM_ROWS);
        let x = g.tensor("per_layer_token_embd.weight").unwrap();
        assert_eq!((x.ty, x.file, x.dims.as_slice()), (gguf::F8, 1, &[ENGRAM_ROW, ENGRAM_ROWS][..]));
        let shard2 = std::fs::metadata(&g.paths[1]).unwrap().len();
        assert_eq!(x.off + x.bytes_of(x.count()) as u64, shard2);
        let mut spans: Vec<(u64, u64, &str)> = g.tensors.values().filter(|t| t.file == 0).map(|t| (t.off, t.off + t.bytes_of(t.count()) as u64, t.name.as_str())).collect();
        spans.sort();
        for w in spans.windows(2) { assert!(w[0].1 <= w[1].0, "{} overlaps {}", w[0].2, w[1].2); assert_eq!(w[1].0 % 32, 0, "{} offset", w[1].2); }
        let shard1 = std::fs::metadata(&g.paths[0]).unwrap().len();
        assert!(spans.last().unwrap().1 <= shard1);
        // nextn is present and validated, but the default plan neither allocates nor reads it
        let mut l = Loader::new(&g, true);
        let p = plan(&mut l, false).unwrap();
        let off_vram = l.v.total;
        assert_eq!(p.blocks.len(), BLOCKS);
        assert!(l.jobs.iter().all(|j| !job_name(j).starts_with("blk.42.") && !job_name(j).starts_with("nextn.")));
        let mut l = Loader::new(&g, true);
        let p = plan(&mut l, true).unwrap();
        assert!(p.nextn.is_some() && l.v.total > off_vram);
        assert!(l.jobs.iter().any(|j| job_name(j) == "blk.42.nextn.eh_proj.weight"));
        // the second-shard F8 table opens through Rows and Place
        let rows = Model::table(&g).unwrap();
        assert_eq!(rows.row(), ENGRAM_ROW);
    }
}
