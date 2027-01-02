// The weights of the DFlash 2 draft model (dflash-*.gguf, in Q4_0, Q8_0 or INT4 Q4_K, with or without BF16 parts), see kernels/dflash.h: in VRAM, but for
// two tables with a row per token of which a guess needs 32 rows a place; they stay in RAM.
use super::model::{run_jobs, Loader, Mat, Weight, ATT, H, HD, HEADS, LAYERS, MIDDLE, VOCAB, WINDOW};
use crate::gguf::{format_name, Aligned, Gguf, Value, BF16, Q4_0, Q4_K, Q8_0};
use crate::hip::Ptr;
use crate::mem;

pub const BLOCK: usize = 16; // the last token and 15 guesses
pub const DKEYS: usize = 8 * HD; // numbers in the keys, and in the values, of one token
pub const QKV: usize = ATT + 2 * DKEYS;
pub const CONV: usize = 4 * H / 16;
pub const RANK: usize = 256;
pub const TAPS: [usize; 5] = [2, 14, 26, 38, 50]; // it sees what goes into these blocks of the model
/// The formats for matrices: kernels/dflash.h has each of its products for these. The convolutions and the gate can be BF16 as well.
pub const KINDS: [u32; 3] = [Q4_0, Q4_K, Q8_0];
/// Those for the two tables in RAM.
const TABLES: [u32; 3] = [Q4_0, Q8_0, BF16];
/// What the header must say.
const SIZES: [(&str, usize); 12] = [("block_count", 5), ("embedding_length", H), ("feed_forward_length", MIDDLE), ("attention.head_count", HEADS), ("attention.head_count_kv", DKEYS / HD), ("attention.key_length", HD), ("attention.sliding_window", WINDOW), ("block_size", BLOCK), ("conv_kernel_size", 2), ("conv_group_size", 16), ("selector_rank", RANK), ("selector_top_k", 16)];

pub struct Layer { pub norm: Ptr, pub conv: Weight, pub base: Ptr, pub qkv: Mat, pub kv: Mat, pub q_norm: Ptr, pub k_norm: Ptr, pub out: Mat, pub ffn_norm: Ptr, pub ffn_conv: Weight, pub ffn_base: Ptr, pub pair: Mat, pub down: Mat }
pub struct Draft { pub layers: Vec<Layer>, pub fc: Mat, pub seen_norm: Ptr, pub norm: Ptr, pub gate: Weight, pub prev: Ptr, pub next: Ptr, pub mask: u32, /// the format of `prev` and `next`
    pub table_ty: u32, pub vram: usize, pub host: usize }
unsafe impl Send for Draft {}
unsafe impl Sync for Draft {}

impl Draft {
    /// Whether this is a draft model for Muse Glimmer 30B that `load` can take.
    pub fn fits(g: &Gguf) -> bool { Draft::usable(g).is_ok() }
    /// What keeps this file from being used as the draft model, by its header alone.
    pub fn usable(g: &Gguf) -> Result<(), String> {
        for (k, want) in SIZES {
            let found = g.int(&format!("dflash.{k}"));
            if found != Some(want as i64) { return Err(format!("it has {k} = {found:?}, and only the one for Muse Glimmer 1.5 30B with {want} is supported")); }
        }
        match g.meta.get("dflash.target_layers") { Some(Value::Ints(t)) if t.iter().map(|&x| x as usize).eq(TAPS) => {} _ => return Err("it looks at other blocks of the model than expected".into()) }
        // tensors that end up in one matrix need one format
        let same = |names: &[String], kinds: &[u32]| -> Result<(), String> {
            let first = g.tensor(&names[0])?.ty;
            for n in names {
                let ty = g.tensor(n)?.ty;
                if !kinds.contains(&ty) { return Err(format!("{n} is in {}, and only {} are supported there", format_name(ty), kinds.iter().map(|&k| format_name(k)).collect::<Vec<_>>().join(", "))); }
                if ty != first { return Err(format!("{n} is in {} and {} in {}: they have to be in the same format", format_name(ty), names[0], format_name(first))); }
            }
            Ok(())
        };
        let small = [&KINDS[..], &[BF16]].concat();
        for i in 0..SIZES[0].1 {
            let n = |x: &str| format!("blk.{i}.{x}.weight");
            same(&[n("attn_q"), n("attn_k"), n("attn_v")], &KINDS)?;
            same(&[n("ffn_gate"), n("ffn_up")], &KINDS)?;
            for x in ["attn_output", "ffn_down"] { same(&[n(x)], &KINDS)?; }
            for x in ["attn_conv_proj", "ffn_conv_proj"] { same(&[n(x)], &small)?; }
        }
        same(&["fc.weight".into()], &KINDS)?;
        same(&["selector_hidden.weight".into()], &small)?;
        same(&["selector_predecessor.weight".into(), "selector_successor.weight".into()], &TABLES)
    }
    pub fn load(g: &Gguf, threads: usize) -> Result<Draft, String> {
        Draft::usable(g)?;
        debug_assert!(TAPS.iter().all(|&t| t < LAYERS));
        let mask = g.int("tokenizer.ggml.mask_token_id").filter(|&m| (0..VOCAB as i64).contains(&m)).ok_or("the draft model names no blank token")? as u32;
        let mut l = Loader::new(g);
        let q = &KINDS;
        let mut layers = vec![];
        for i in 0..5 {
            let n = |x: &str| format!("blk.{i}.{x}.weight");
            let qkv = l.mat(&[(n("attn_q"), ATT), (n("attn_k"), DKEYS), (n("attn_v"), DKEYS)], false, H, q)?;
            // Q4_0 and Q8_0 keep their scales in a separate piece, so the last rows can point into the combined matrix; Q4_K packs all of a
            // matrix together, so the keys and values get a matrix of their own.
            let kv = if qkv.ty != Q4_K { Mat { w: qkv.w + if qkv.ty == Q8_0 { ATT * H } else { ATT * H / 2 } as Ptr, s: qkv.s + (ATT * H / 16) as Ptr, n: 2 * DKEYS, rows: 2 * DKEYS, ..qkv } } else { l.mat(&[(n("attn_k"), DKEYS), (n("attn_v"), DKEYS)], false, H, q)? };
            layers.push(Layer {
                norm: l.floats(&n("attn_norm"), H)?, conv: l.weight(&n("attn_conv_proj"), H, CONV)?, base: l.floats(&format!("blk.{i}.attn_conv_base"), 4 * H)?,
                qkv, kv,
                q_norm: l.floats(&n("attn_q_norm"), HD)?, k_norm: l.floats(&n("attn_k_norm"), HD)?, out: l.mat(&[(n("attn_output"), H)], false, ATT, q)?,
                ffn_norm: l.floats(&n("ffn_norm"), H)?, ffn_conv: l.weight(&n("ffn_conv_proj"), H, CONV)?, ffn_base: l.floats(&format!("blk.{i}.ffn_conv_base"), 4 * H)?,
                pair: l.mat(&[(n("ffn_gate"), MIDDLE), (n("ffn_up"), MIDDLE)], true, H, q)?, down: l.mat(&[(n("ffn_down"), H)], false, MIDDLE, q)?,
            });
        }
        let fc = l.mat(&[("fc.weight".into(), H)], false, TAPS.len() * H, q)?;
        let (seen_norm, norm) = (l.floats("enc.output_norm.weight", H)?, l.floats("output_norm.weight", H)?);
        let gate = l.weight("selector_hidden.weight", H, RANK)?;
        run_jobs(g, std::mem::take(&mut l.jobs), threads)?;
        let table_ty = g.tensor("selector_predecessor.weight")?.ty;
        // bytes of 32 numbers, without their scale: BF16 has none
        let each = match table_ty { BF16 => 64, Q8_0 => 32, _ => 16 };
        let size = VOCAB * RANK / 32 * if table_ty == BF16 { each } else { each + 2 };
        let host = (2 * size).next_multiple_of(4096);
        let (p, at) = mem::gpu_host(host)?;
        let mut buf = Aligned::new();
        for (i, name) in ["selector_predecessor.weight", "selector_successor.weight"].iter().enumerate() {
            let t = g.tensor(name)?;
            if t.count() != VOCAB * RANK { return Err(format!("{name}: expected {VOCAB} rows of {RANK}, found {:?}", t.dims)); }
            const CHUNK: usize = 8192;
            for from in (0..VOCAB).step_by(CHUNK) {
                let d = g.read(t, from * RANK, CHUNK.min(VOCAB - from) * RANK, &mut buf)?;
                let (to, first) = (unsafe { p.add(i * size) }, from * RANK / 32);
                if table_ty == BF16 { unsafe { std::ptr::copy_nonoverlapping(d.as_ptr(), to.add(first * each), d.len()); } continue; }
                // all the numbers, then all the scales
                for (b, x) in d.chunks_exact(each + 2).enumerate() {
                    unsafe { std::ptr::copy_nonoverlapping(x.as_ptr().add(2), to.add((first + b) * each), each); std::ptr::copy_nonoverlapping(x.as_ptr(), to.add(VOCAB * RANK / 32 * each + (first + b) * 2), 2); }
                }
            }
        }
        Ok(Draft { layers, fc, seen_norm, norm, gate, prev: at, next: at + size as Ptr, mask, table_ty, vram: l.vram, host })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{Tensor, NVFP4, Q6_K};
    /// The header of a draft model: `mat` is the format of its matrices, `small` that of the convolutions, the gate and the selector's tables.
    fn header(mat: u32, small: u32) -> Gguf {
        let t = |name: String, ty: u32, dims: &[usize]| Tensor { name, ty, dims: dims.to_vec(), file: 0, off: 0 };
        let mut v = vec![t("fc.weight".into(), mat, &[TAPS.len() * H, H]), t("selector_hidden.weight".into(), small, &[H, RANK])];
        for x in ["predecessor", "successor"] { v.push(t(format!("selector_{x}.weight"), small, &[RANK, VOCAB])); }
        for i in 0..5 {
            for (x, k, n) in [("attn_q", H, ATT), ("attn_k", H, DKEYS), ("attn_v", H, DKEYS), ("attn_output", ATT, H), ("ffn_gate", H, MIDDLE), ("ffn_up", H, MIDDLE), ("ffn_down", MIDDLE, H)] { v.push(t(format!("blk.{i}.{x}.weight"), mat, &[k, n])); }
            for x in ["attn_conv_proj", "ffn_conv_proj"] { v.push(t(format!("blk.{i}.{x}.weight"), small, &[H, CONV])); }
        }
        let mut g = Gguf::listed(v);
        for (k, n) in SIZES { g.meta.insert(format!("dflash.{k}"), Value::Int(n as i64)); }
        g.meta.insert("dflash.target_layers".into(), Value::Ints(TAPS.iter().map(|&t| t as i64).collect()));
        g
    }
    #[test] fn formats_are_known_before_loading() {
        // nokeep labs, Meta and Unsloth's Q4_K_M, Unsloth's Q8_0
        for (mat, small) in [(Q4_0, Q4_0), (Q4_K, BF16), (Q8_0, Q8_0), (Q8_0, BF16)] { assert_eq!(Draft::usable(&header(mat, small)), Ok(()), "{mat} {small}"); }
        // Unsloth's other two, and one with the selector's tables in Q4_K
        for (mat, small, named) in [(BF16, BF16, "BF16"), (NVFP4, BF16, "NVFP4"), (Q4_K, Q4_K, "Q4_K")] {
            let g = header(mat, small);
            let e = Draft::usable(&g).unwrap_err();
            assert!(e.contains(named) && e.contains("Q8_0"), "{e}");
            assert!(!Draft::fits(&g));
        }
    }
    #[test] fn matrices_that_lie_together_share_a_format() {
        for (name, ty) in [("blk.3.attn_v.weight", Q4_0), ("blk.1.ffn_up.weight", Q4_0), ("selector_successor.weight", BF16)] {
            let mut g = header(Q8_0, Q8_0);
            g.tensors.get_mut(name).unwrap().ty = ty;
            let e = Draft::usable(&g).unwrap_err();
            assert!(e.contains(name), "{e}");
        }
        // those that stand alone may differ
        let mut g = header(Q8_0, Q8_0);
        g.tensors.get_mut("blk.2.ffn_down.weight").unwrap().ty = Q4_K;
        assert_eq!(Draft::usable(&g), Ok(()));
        g.tensors.get_mut("blk.2.ffn_down.weight").unwrap().ty = Q6_K;
        assert!(Draft::usable(&g).unwrap_err().contains("blk.2.ffn_down.weight"));
    }
    #[test] fn other_models_are_told_apart() {
        let mut g = header(Q4_0, Q4_0);
        g.meta.insert("dflash.embedding_length".into(), Value::Int(4096));
        assert!(Draft::usable(&g).unwrap_err().contains("embedding_length"));
        let mut g = header(Q4_0, Q4_0);
        g.meta.insert("dflash.target_layers".into(), Value::Ints(vec![1, 2, 3, 4, 5]));
        assert!(Draft::usable(&g).is_err());
        let mut g = header(Q4_0, Q4_0);
        g.tensors.remove("fc.weight");
        assert!(Draft::usable(&g).is_err());
    }
}
