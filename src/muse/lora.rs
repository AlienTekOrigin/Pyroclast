// LoRA adapters for Muse Glimmer 1.5 30B: GGUF rank-16 adapters on attn_output and ffn_down.
// A is reordered into 16 x 16 blocks at upload, and B lies as [out][rank] in f16; both are read by the LoRA kernels in kernels/muse.cpp.
use super::model::{ATT, H, LAYERS, MIDDLE};
use crate::gguf::{Aligned, Gguf, Value, F16};
use crate::hip::{self, Ptr, Stream};
use std::path::Path;

pub const RANK: usize = 16;
const TILE: usize = 16; // A blocks are TILE x TILE, as in kernels/muse.cpp
const ATTN_A: usize = ATT * RANK * 2;
const ATTN_B: usize = H * RANK * 2;
const DOWN_A: usize = MIDDLE * RANK * 2;
const DOWN_B: usize = H * RANK * 2;
const PER_LAYER: usize = ATTN_A + ATTN_B + DOWN_A + DOWN_B;

#[derive(Clone, Copy)]
pub struct Pair { pub a: Ptr, pub b: Ptr }
#[derive(Clone, Copy)]
pub struct Layer { pub out: Pair, pub down: Pair }

/// The validated adapter in RAM, before the model takes its time and VRAM.
pub struct Prepared { raw: Vec<u8>, scale: f32 }

pub struct Lora {
    pub layers: Vec<Layer>,
    pub z: Ptr,
    pub scale: f32,
    pub vram: usize,
}
unsafe impl Send for Lora {}
unsafe impl Sync for Lora {}

fn text<'a>(g: &'a Gguf, key: &str) -> Option<&'a str> {
    match g.meta.get(key) { Some(Value::Str(v)) => std::str::from_utf8(v).ok(), _ => None }
}

impl Lora {
    /// Checks the adapter and reads its weights into RAM.
    pub fn prepare(path: &Path, user_scale: f32) -> Result<Prepared, String> {
        if path.is_dir() { return Err(format!("{}: --lora needs a GGUF adapter file, not a folder", path.display())); }
        if !path.is_file() { return Err(format!("{}: --lora adapter file not found", path.display())); }
        if !user_scale.is_finite() || user_scale < 0.0 { return Err("--lora-scale must be non-negative and finite".into()); }
        let g = Gguf::open(path)?;
        if text(&g, "general.architecture") != Some("muse-glimmer") {
            return Err(format!("{}: this LoRA adapter is not for Muse Glimmer 1.5 (general.architecture)", path.display()));
        }
        if text(&g, "general.type") != Some("adapter") || text(&g, "adapter.type") != Some("lora") {
            return Err(format!("{}: expected a LoRA adapter (general.type = adapter, adapter.type = lora)", path.display()));
        }
        let alpha = match g.meta.get("adapter.lora.alpha") {
            Some(Value::Float(x)) => *x as f32,
            Some(Value::Int(x)) => *x as f32,
            None => 1.0,
            Some(_) => return Err("adapter.lora.alpha must be a number".into()),
        };
        if !alpha.is_finite() || alpha <= 0.0 { return Err("adapter.lora.alpha must be positive and finite".into()); }
        if g.tensors.len() != LAYERS * 4 {
            return Err(format!("this LoRA adapter has {} tensors; Muse Glimmer 1.5 needs exactly {} (rank {RANK}, attn_output and ffn_down)", g.tensors.len(), LAYERS * 4));
        }
        let mut raw = vec![0u8; LAYERS * PER_LAYER];
        let mut stage = Aligned::new();
        {
            let mut add = |name: &str, dst: usize, dims: [usize; 2]| -> Result<(), String> {
                let t = g.tensor(name)?;
                if t.ty != F16 || t.dims != dims {
                    return Err(format!("{name}: expected F16 {:?}, found type {} {:?}", dims, t.ty, t.dims));
                }
                let bytes = dims[0] * dims[1] * 2;
                if t.bytes_of(t.count()) != bytes || dst + bytes > raw.len() { return Err(format!("{name}: unexpected size")); }
                let d = g.read(t, 0, t.count(), &mut stage)?;
                raw[dst..dst + bytes].copy_from_slice(d);
                Ok(())
            };
            for i in 0..LAYERS {
                let at = i * PER_LAYER;
                add(&format!("blk.{i}.attn_output.weight.lora_a"), at, [ATT, RANK])?;
                add(&format!("blk.{i}.attn_output.weight.lora_b"), at + ATTN_A, [RANK, H])?;
                add(&format!("blk.{i}.ffn_down.weight.lora_a"), at + ATTN_A + ATTN_B, [MIDDLE, RANK])?;
                add(&format!("blk.{i}.ffn_down.weight.lora_b"), at + ATTN_A + ATTN_B + DOWN_A, [RANK, H])?;
            }
        }
        let scale = alpha / RANK as f32 * user_scale;
        if !scale.is_finite() { return Err("--lora-scale gives a non-finite adapter scale".into()); }
        Ok(Prepared { raw, scale })
    }

    /// Sends the prepared weights to VRAM.
    pub fn upload(p: Prepared) -> Result<Lora, String> {
        let Prepared { mut raw, scale } = p;
        for i in 0..LAYERS {
            let at = i * PER_LAYER;
            tile_a(&mut raw, at, ATT);
            tile_a(&mut raw, at + ATTN_A + ATTN_B, MIDDLE);
        }
        hip::bind_thread();
        let base = hip::try_malloc(raw.len()).map_err(|e| format!("not enough VRAM for the LoRA adapter: {e}"))?;
        let stream = Stream::new();
        stream.copy_h2d(base, raw.as_ptr(), raw.len());
        stream.sync();
        let layers = (0..LAYERS).map(|i| {
            let at = base + (i * PER_LAYER) as Ptr;
            Layer {
                out: Pair { a: at, b: at + ATTN_A as Ptr },
                down: Pair { a: at + (ATTN_A + ATTN_B) as Ptr, b: at + (ATTN_A + ATTN_B + DOWN_A) as Ptr },
            }
        }).collect();
        Ok(Lora { layers, z: 0, scale, vram: raw.len() })
    }
}

/// A [16][K] -> [K / TILE][16][TILE]: one column block of all 16 rows lies together.
fn tile_a(buf: &mut [u8], at: usize, k: usize) {
    let a = &mut buf[at..at + k * RANK * 2];
    let mut tmp = vec![0u8; a.len()];
    for s in 0..k / TILE {
        for r in 0..RANK {
            let src = (r * k + s * TILE) * 2;
            let dst = (s * RANK + r) * TILE * 2;
            tmp[dst..dst + TILE * 2].copy_from_slice(&a[src..src + TILE * 2]);
        }
    }
    a.copy_from_slice(&tmp);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_is_tiled_in_blocks() {
        let k = 32usize;
        let mut buf = vec![0u8; k * RANK * 2];
        for r in 0..RANK {
            for c in 0..k {
                let at = (r * k + c) * 2;
                buf[at..at + 2].copy_from_slice(&((r * k + c) as u16).to_le_bytes());
            }
        }
        tile_a(&mut buf, 0, k);
        for s in 0..k / TILE {
            for r in 0..RANK {
                for c in 0..TILE {
                    let at = ((s * RANK + r) * TILE + c) * 2;
                    let want = ((r * k + s * TILE + c) as u16).to_le_bytes();
                    assert_eq!(&buf[at..at + 2], &want);
                }
            }
        }
    }
}
