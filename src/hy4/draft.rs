// Hy4.1 flash drafters in one place: the in-model nextn/MTP block 42 and the external DFly2.1
// drafter (hy_v4_next_dfly). DFly uses five dense layers that read the target's sparse MLA latent
// cache and indexer top-k, with fuse012 MTP fusion, low-rank logit correction and a confidence head.
// Dense DFly matrices use the same formats as the trunk: Q8_0 keeps its fast layout and every other
// supported format stays in the shared any.rs layout.
use super::model::{self, Attn, Job, Loader, Mat, Moe, TiledQ8, H, KEY_LEN, KVR, NOPE, HEADS_SPARSE, KEY_MLA, VAL_MLA, QR, ROT, INDEXER_LAYERS, INDEXER_HEADS, INDEXER_KEY, KPOOL, LATENT, M, EXPERTS, NEXTN, NEXTN_KIND, is_sparse, NORM_EPS};
use crate::gguf::{self, Gguf, Value};
use crate::hip::Ptr;
use crate::store::Store;

pub const LAYERS: usize = 5;
pub const FFN: usize = 9216;
pub const RANK: usize = 128;
/// Most draft slots the SSE/scratch buffers hold (the target pass has VT = 16 rows including the anchor).
pub const MAX_Q: usize = 15;
pub const TARGET_KV: [usize; 5] = [25, 29, 33, 37, 41];
pub const TARGET_INDEX: [usize; 5] = [25, 29, 33, 37, 41];

pub struct Layer {
    pub norm: Ptr,
    pub q_a: Mat, pub q_a_norm: Ptr, pub q_b: Mat,
    pub kv_a: Mat, pub kv_a_norm: Ptr,
    pub k_b: TiledQ8, pub v_b: TiledQ8,
    pub sinks: Ptr, pub gate: Mat, pub output: Mat, pub post_norm: Ptr,
    pub ffn_norm: Ptr, pub ffn_gate: Mat, pub ffn_up: Mat, pub ffn_down: Mat,
}

/// The in-model nextn/MTP block (blk.42) of a Hy4.1 flash file loaded with `--draft on`.
pub struct Nextn {
    pub enorm: Ptr, pub hnorm: Ptr, pub join_e: Mat, pub join_h: Mat,
    pub attn: Attn, pub ffn_norm: Ptr, pub post_ffw_norm: Ptr,
    pub moe: Box<Moe>, pub head_norm: Ptr,
}

/// One drafter interface: the in-model nextn block or the external DFly2.1 sidecar.
pub enum Drafter {
    Nextn(Box<Nextn>),
    Dfly(Box<Dfly>),
}

pub struct Dfly {
    pub layers: Vec<Layer>,
    pub fusion_eh: Mat,
    pub fusion_enorm: Ptr, pub fusion_hnorm: Ptr,
    pub fusion_gate: Ptr, pub fusion_gate1: Ptr, pub fusion_gate2: Ptr,
    pub corr_hnorm: Ptr, pub corr_enorm: Ptr,
    pub corr_gate: Mat, pub corr_up: Mat, pub corr_down: Mat, pub corr_out: Mat,
    pub corr_scale: Vec<f32>,
    pub conf_w: Ptr, pub conf_b: Ptr,
    pub norm: Ptr,
    pub mask: u32,
    pub target_kv: [usize; LAYERS],
    pub target_index: [usize; LAYERS],
    pub slots: usize,
    pub vram: usize,
}

fn arch(g: &Gguf) -> bool {
    matches!(g.meta.get("general.architecture"), Some(Value::Str(s)) if s == b"hy_v4_next_dfly")
}
fn layers(g: &Gguf, key: &str) -> Result<[usize; LAYERS], String> {
    let a = match g.meta.get(&format!("hy_v4_next_dfly.{key}")) {
        Some(Value::Ints(v)) if v.len() == LAYERS => v,
        _ => return Err(format!("the drafter names no usable {key} list")),
    };
    let mut out = [0usize; LAYERS];
    for (i, &x) in a.iter().enumerate() {
        if x < 1 || x >= model::BLOCKS as i64 || !is_sparse(x as usize) || !INDEXER_LAYERS.contains(&(x as usize)) {
            return Err(format!("the drafter's {key}[{i}] = {x} is not a sparse Hy4 trunk layer"));
        }
        out[i] = x as usize;
    }
    Ok(out)
}

impl Dfly {
    pub fn fits(g: &Gguf) -> bool {
        arch(g) && g.int("hy_v4_next_dfly.block_count") == Some(LAYERS as i64) && g.int("hy_v4_next_dfly.embedding_length") == Some(H as i64)
    }

    pub fn load(g: &Gguf, threads: usize) -> Result<Dfly, String> {
        if !arch(g) { return Err("this file is not a Hy4 DFly2.1 drafter (general.architecture hy_v4_next_dfly)".into()); }
        let want = |k: &str, v: i64| -> Result<(), String> {
            let got = g.int(&format!("hy_v4_next_dfly.{k}"));
            if got != Some(v) { return Err(format!("the drafter has {k} = {got:?}; only the Hy4.1 flash DFly2.1 drafter with {v} is supported")); }
            Ok(())
        };
        want("schema_version", 2)?;
        want("block_count", LAYERS as i64)?;
        want("embedding_length", H as i64)?;
        want("feed_forward_length", FFN as i64)?;
        want("attention.head_count", HEADS_SPARSE as i64)?;
        want("attention.q_lora_rank", QR as i64)?;
        want("attention.kv_lora_rank", KVR as i64)?;
        want("attention.key_length_mla", KEY_MLA as i64)?;
        want("attention.value_length_mla", VAL_MLA as i64)?;
        want("rope.dimension_count", ROT as i64)?;
        want("target_index_top_k", model::TOP_K as i64)?;
        want("logit_correction_rank", RANK as i64)?;
        if g.int("hy_v4_next_dfly.has_confidence_head") != Some(1) { return Err("the drafter has no confidence head".into()); }
        if !matches!(g.meta.get("hy_v4_next_dfly.mtp_fusion"), Some(Value::Str(s)) if s == b"fuse012") {
            return Err("the drafter does not use fuse012 MTP fusion".into());
        }
        if let Some(e) = match g.meta.get("hy_v4_next_dfly.attention.layer_norm_rms_epsilon") {
            Some(Value::Float(f)) => Some(*f), Some(Value::Int(i)) => Some(*i as f64), _ => None,
        } {
            if (e - NORM_EPS).abs() > 1e-7 { return Err(format!("the drafter's RMS epsilon is {e}, expected {NORM_EPS}")); }
        }
        let target_kv = layers(g, "target_kv_layers")?;
        let target_index = layers(g, "target_index_layers")?;
        if target_kv.iter().zip(target_index.iter()).any(|(a, b)| a != b) {
            return Err("the drafter's target index layers differ from its target KV layers".into());
        }
        for i in 0..LAYERS {
            for j in i + 1..LAYERS {
                if target_kv[i] == target_kv[j] { return Err("the drafter's target KV layers are not distinct".into()); }
            }
        }
        let mask = g.int("tokenizer.ggml.mask_token_id").filter(|&m| (0..model::VOCAB as i64).contains(&m)).ok_or("the drafter names no blank token")? as u32;
        let corr_scale = g.floats("dfly_correction_scale.weight")?;
        if corr_scale.is_empty() || corr_scale.len() > MAX_Q {
            return Err(format!("the drafter has {} correction slots", corr_scale.len()));
        }
        let slots = corr_scale.len();
        let mut l = Loader::new(g, false);
        let mut fl = Vec::with_capacity(LAYERS);
        for i in 0..LAYERS {
            let n = |s: &str| format!("blk.{i}.{s}.weight");
            fl.push(Layer {
                norm: l.floats(&n("attn_norm"), H)?,
                q_a: l.mat(&n("attn_q_a"), H, QR)?,
                q_a_norm: l.floats(&n("attn_q_a_norm"), QR)?,
                q_b: l.mat(&n("attn_q_b"), QR, HEADS_SPARSE * KEY_MLA)?,
                kv_a: l.mat(&n("attn_kv_a_mqa"), H, KEY_LEN)?,
                kv_a_norm: l.floats(&n("attn_kv_a_norm"), KVR)?,
                k_b: l.tiled(&n("attn_k_b"), NOPE, KVR, HEADS_SPARSE)?,
                v_b: l.tiled(&n("attn_v_b"), KVR, VAL_MLA, HEADS_SPARSE)?,
                sinks: l.floats(&n("attn_sinks"), HEADS_SPARSE)?,
                gate: l.mat(&n("attn_gate"), H, HEADS_SPARSE * VAL_MLA)?,
                output: l.mat(&n("attn_output"), HEADS_SPARSE * VAL_MLA, H)?,
                post_norm: l.floats(&n("post_attention_norm"), H)?,
                ffn_norm: l.floats(&n("ffn_norm"), H)?,
                ffn_gate: l.mat(&n("ffn_gate"), H, FFN)?,
                ffn_up: l.mat(&n("ffn_up"), H, FFN)?,
                ffn_down: l.mat(&n("ffn_down"), FFN, H)?,
            });
        }
        let fusion_eh = l.mat("dfly_fusion_eh.weight", 2 * H, H)?;
        let (fusion_enorm, fusion_hnorm) = (l.floats("dfly_fusion_enorm.weight", H)?, l.floats("dfly_fusion_hnorm.weight", H)?);
        let (fusion_gate, fusion_gate1, fusion_gate2) = (l.floats("dfly_fusion_gate.weight", H)?, l.floats("dfly_fusion_gate1.weight", H)?, l.floats("dfly_fusion_gate2.weight", H)?);
        let (corr_hnorm, corr_enorm) = (l.floats("dfly_correction_hnorm.weight", H)?, l.floats("dfly_correction_enorm.weight", H)?);
        let corr_gate = l.mat("dfly_correction_gate.weight", 2 * H, H)?;
        let corr_up = l.mat("dfly_correction_up.weight", 2 * H, H)?;
        let corr_down = l.mat("dfly_correction_down.weight", H, RANK)?;
        let corr_out = l.mat("dfly_correction_out.weight", RANK, model::VOCAB)?;
        let conf_w = l.floats("dfly_confidence.weight", H + RANK)?;
        let conf_b = l.floats("dfly_confidence.bias", 1)?;
        let norm = l.floats("output_norm.weight", H)?;
        let jobs = std::mem::take(&mut l.jobs);
        model::run_all(g, jobs, threads.max(1), &Store::none(), &[], std::ptr::null_mut(), false)?;
        let vram = l.vram();
        Ok(Dfly {
            layers: fl, fusion_eh, fusion_enorm, fusion_hnorm, fusion_gate, fusion_gate1, fusion_gate2,
            corr_hnorm, corr_enorm, corr_gate, corr_up, corr_down, corr_out, corr_scale: corr_scale.to_vec(),
            conf_w, conf_b, norm, mask, target_kv, target_index, slots, vram,
        })
    }
}

/// Validates the in-model block 42 nextn/MTP tensors.
pub(crate) fn check_nextn(g: &Gguf) -> Result<(), String> {
    let b = NEXTN;
    let n = |s: &str| format!("blk.{b}.{s}");
    let heads = HEADS_SPARSE;
    let qdim = heads * KEY_MLA;
    let vdim = heads * VAL_MLA;
    let bf = gguf::BF16;
    let f32 = gguf::F32;
    model::want(g, &n("attn_norm.weight"), f32, &[H])?;
    model::want(g, &n("attn_q_a.weight"), bf, &[H, QR])?;
    model::want(g, &n("attn_q_a_norm.weight"), f32, &[QR])?;
    model::want(g, &n("attn_q_b.weight"), bf, &[QR, qdim])?;
    model::want(g, &n("attn_kv_a_mqa.weight"), bf, &[H, KEY_LEN])?;
    model::want(g, &n("attn_kv_a_norm.weight"), f32, &[KVR])?;
    model::want(g, &n("attn_k_b.weight"), bf, &[NOPE, KVR, heads])?;
    model::want(g, &n("attn_v_b.weight"), bf, &[KVR, VAL_MLA, heads])?;
    model::want(g, &n("attn_gate.weight"), bf, &[H, vdim])?;
    model::want(g, &n("attn_output.weight"), bf, &[vdim, H])?;
    model::want(g, &n("attn_sinks.weight"), f32, &[heads])?;
    model::want(g, &n("post_attention_norm.weight"), f32, &[H])?;
    model::want(g, &n("ffn_norm.weight"), f32, &[H])?;
    model::want(g, &n("ffn_gate_inp.weight"), f32, &[H, EXPERTS])?;
    model::want(g, &format!("blk.{b}.exp_probs_b.bias"), f32, &[EXPERTS])?;
    model::want(g, &n("ffn_routed_down.weight"), bf, &[H, LATENT])?;
    model::want(g, &n("ffn_routed_up.weight"), bf, &[LATENT, H])?;
    model::want(g, &n("ffn_gate_shexp.weight"), bf, &[H, M])?;
    model::want(g, &n("ffn_up_shexp.weight"), bf, &[H, M])?;
    model::want(g, &n("ffn_down_shexp.weight"), bf, &[M, H])?;
    model::want(g, &n("ffn_gate_exps.weight"), bf, &[LATENT, M, EXPERTS])?;
    model::want(g, &n("ffn_up_exps.weight"), bf, &[LATENT, M, EXPERTS])?;
    model::want(g, &n("ffn_down_exps.weight"), bf, &[M, LATENT, EXPERTS])?;
    model::want(g, &n("post_ffw_norm.weight"), f32, &[H])?;
    model::want(g, &n("indexer.attn_k.weight"), bf, &[H, INDEXER_KEY])?;
    model::want(g, &n("indexer.attn_q_b.weight"), bf, &[QR, INDEXER_HEADS * INDEXER_KEY])?;
    model::want(g, &n("indexer.k_norm.weight"), f32, &[INDEXER_KEY])?;
    model::want(g, &n("indexer.proj.weight"), bf, &[H, INDEXER_HEADS])?;
    model::want(g, &n("indexer_compressor_ape.weight"), f32, &[INDEXER_KEY, KPOOL])?;
    model::want(g, &n("indexer_compressor_gate.weight"), bf, &[INDEXER_KEY, INDEXER_KEY])?;
    model::want(g, &n("indexer_compressor_norm.weight"), f32, &[INDEXER_KEY])?;
    model::want(g, &n("indexer_compressor_value.weight"), bf, &[INDEXER_KEY, INDEXER_KEY])?;
    model::want(g, "blk.42.nextn.eh_proj.weight", bf, &[2 * H, H])?;
    model::want(g, "blk.42.nextn.enorm.weight", f32, &[H])?;
    model::want(g, "blk.42.nextn.hnorm.weight", f32, &[H])?;
    model::want(g, "blk.42.nextn.shared_head_norm.weight", f32, &[H])?;
    Ok(())
}

/// Loads block 42 nextn/MTP into VRAM and adds its routed experts to the target's expert kinds.
pub(crate) fn load_nextn(l: &mut Loader, kinds: &mut Vec<u16>) -> Result<Nextn, String> {
    let b = NEXTN;
    let n = |s: &str| format!("blk.{b}.{s}");
    let heads = HEADS_SPARSE;
    let qdim = heads * KEY_MLA;
    let vdim = heads * VAL_MLA;
    let indexer = model::Indexer {
        attn_k: l.q8_bf16(&n("indexer.attn_k.weight"), H, INDEXER_KEY, H, 0)?,
        attn_q_b: l.q8_bf16(&n("indexer.attn_q_b.weight"), QR, INDEXER_HEADS * INDEXER_KEY, QR, 0)?,
        k_norm: l.floats(&n("indexer.k_norm.weight"), INDEXER_KEY)?,
        proj: l.floats(&n("indexer.proj.weight"), H * INDEXER_HEADS)?,
        comp_ape: l.floats(&n("indexer_compressor_ape.weight"), INDEXER_KEY * KPOOL)?,
        comp_gate: l.q8_bf16(&n("indexer_compressor_gate.weight"), INDEXER_KEY, INDEXER_KEY, INDEXER_KEY, 0)?,
        comp_gate_f32: 0,
        comp_norm: l.floats(&n("indexer_compressor_norm.weight"), INDEXER_KEY)?,
        comp_value: l.q8_bf16(&n("indexer_compressor_value.weight"), INDEXER_KEY, INDEXER_KEY, INDEXER_KEY, 0)?,
        comp_value_f32: 0,
    };
    let attn = Attn {
        norm: l.floats(&n("attn_norm.weight"), H)?,
        q_a: l.q8_bf16(&n("attn_q_a.weight"), H, QR, H, 0)?,
        q_a_norm: l.floats(&n("attn_q_a_norm.weight"), QR)?,
        q_b: l.q8_bf16(&n("attn_q_b.weight"), QR, qdim, QR, 0)?,
        kv_a_mqa: l.q8_bf16(&n("attn_kv_a_mqa.weight"), H, KEY_LEN, H, 0)?,
        kv_a_norm: l.floats(&n("attn_kv_a_norm.weight"), KVR)?,
        k_b: l.tiled_bf16(&n("attn_k_b.weight"), NOPE, KVR, heads)?,
        v_b: l.tiled_bf16(&n("attn_v_b.weight"), KVR, VAL_MLA, heads)?,
        gate: l.q8_bf16(&n("attn_gate.weight"), H, vdim, H, 0)?,
        output: l.q8_bf16(&n("attn_output.weight"), vdim, H, vdim, 0)?,
        sinks: l.floats(&n("attn_sinks.weight"), heads)?,
        post_norm: l.floats(&n("post_attention_norm.weight"), H)?,
        indexer: Some(indexer),
    };
    let ffn_norm = l.floats(&n("ffn_norm.weight"), H)?;
    let post_ffw_norm = l.floats(&n("post_ffw_norm.weight"), H)?;
    for (which, suffix) in ["gate", "up", "down"].iter().enumerate() {
        let name = n(&format!("ffn_{suffix}_exps.weight"));
        for e in 0..EXPERTS { l.jobs.push(Job::Experts { name: name.clone(), b, which, e0: e, e1: e + 1 }); }
    }
    kinds.push(NEXTN_KIND);
    Ok(Nextn {
        enorm: l.floats(&n("nextn.enorm.weight"), H)?,
        hnorm: l.floats(&n("nextn.hnorm.weight"), H)?,
        join_e: l.q8_bf16(&n("nextn.eh_proj.weight"), H, H, 2 * H, 0)?,
        join_h: l.q8_bf16(&n("nextn.eh_proj.weight"), H, H, 2 * H, H)?,
        attn, ffn_norm, post_ffw_norm,
        moe: Box::new(Moe {
            router: l.floats(&n("ffn_gate_inp.weight"), H * EXPERTS)?,
            bias: l.floats(&n("exp_probs_b.bias"), EXPERTS)?,
            routed_down: l.q8_bf16(&n("ffn_routed_down.weight"), H, LATENT, H, 0)?,
            routed_up: l.q8_bf16(&n("ffn_routed_up.weight"), LATENT, H, LATENT, 0)?,
            shared_gate: l.q8_bf16(&n("ffn_gate_shexp.weight"), H, M, H, 0)?,
            shared_up: l.q8_bf16(&n("ffn_up_shexp.weight"), H, M, H, 0)?,
            shared_down: l.q8_bf16(&n("ffn_down_shexp.weight"), M, H, M, 0)?,
            kind: NEXTN_KIND,
        }),
        head_norm: l.floats(&n("nextn.shared_head_norm.weight"), H)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Gguf;

    fn header() -> Gguf {
        let mut g = Gguf::listed(vec![]);
        for (k, v) in [
            ("general.architecture", Value::Str(b"hy_v4_next_dfly".to_vec())),
            ("hy_v4_next_dfly.block_count", Value::Int(LAYERS as i64)),
            ("hy_v4_next_dfly.embedding_length", Value::Int(H as i64)),
        ] { g.meta.insert(k.into(), v); }
        g
    }

    #[test] fn fits_checks_the_draft_architecture() {
        let g = header();
        assert!(Dfly::fits(&g));
        let mut other = Gguf::listed(vec![]);
        other.meta.insert("general.architecture".into(), Value::Str(b"hy_v4_flash".to_vec()));
        assert!(!Dfly::fits(&other));
        let mut wrong = header();
        wrong.meta.insert("hy_v4_next_dfly.block_count".into(), Value::Int(4));
        assert!(!Dfly::fits(&wrong));
    }

    #[test] fn target_layers_must_be_distinct_sparse_trunk_layers() {
        let mut g = header();
        g.meta.insert("hy_v4_next_dfly.target_kv_layers".into(), Value::Ints(TARGET_KV.iter().map(|&x| x as i64).collect()));
        g.meta.insert("hy_v4_next_dfly.target_index_layers".into(), Value::Ints(TARGET_INDEX.iter().map(|&x| x as i64).collect()));
        assert_eq!(layers(&g, "target_kv_layers").unwrap(), TARGET_KV);
        g.meta.insert("hy_v4_next_dfly.target_index_layers".into(), Value::Ints(vec![24, 29, 33, 37, 41]));
        assert!(layers(&g, "target_index_layers").is_err());
        g.meta.insert("hy_v4_next_dfly.target_kv_layers".into(), Value::Ints(vec![25, 29, 33, 37]));
        assert!(layers(&g, "target_kv_layers").is_err());
    }
}
