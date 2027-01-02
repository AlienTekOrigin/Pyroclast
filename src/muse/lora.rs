// LoRA adapters for Muse Glimmer 1.5 30B, as GGUF files: of any rank up to MOST, for any of the matrices in PLACES.
// The kernels in kernels/muse.cpp take rank 16. A higher one is cut into slices of 16, each of which is an adapter of its own, and the last one filled up with zeros.
// A is reordered into 16 x 16 blocks at upload, and B lies as [out][rank] in f16.
use super::model::{ATT, H, KEYS, LAYERS, MIDDLE, QKGV};
use crate::gguf::{Aligned, Gguf, Value, F16};
use crate::hip::{self, Ptr, Stream};
use std::path::Path;

pub const RANK: usize = 16; // of a slice
const MOST: usize = 256;
const TILE: usize = 16; // A blocks are TILE x TILE, as in kernels/muse.cpp

/// A matrix that an adapter may change: its name, columns and rows, and where its rows lie among the results of one token, which are `stride` numbers.
pub struct Place { pub name: &'static str, pub k: usize, pub n: usize, pub at: usize, pub stride: usize }
const fn place(name: &'static str, k: usize, n: usize, at: usize, stride: usize) -> Place { Place { name, k, n, at, stride } }
/// The first four are calculated together (`mul_qkgv`).
pub const PLACES: [Place; 6] = [
    place("attn_q", H, ATT, 0, QKGV), place("attn_gate", H, ATT, ATT, QKGV), place("attn_k", H, KEYS, 2 * ATT, QKGV), place("attn_v", H, KEYS, 2 * ATT + KEYS, QKGV),
    place("attn_output", ATT, H, 0, H), place("ffn_down", MIDDLE, H, 0, H),
];
pub const QKGV_PLACES: std::ops::Range<usize> = 0..4;
pub const OUT: std::ops::Range<usize> = 4..5;
pub const DOWN: std::ops::Range<usize> = 5..6;

#[derive(Clone, Copy)]
pub struct Pair { pub a: Ptr, pub b: Ptr }
/// The slices for each of PLACES.
pub type Layer = [Vec<Pair>; PLACES.len()];

/// The validated adapter in RAM, before the model takes its time and VRAM. `slices`: layer, place, and where A and B begin in `raw`.
pub struct Prepared { raw: Vec<u8>, slices: Vec<(usize, usize, usize, usize)>, scale: f32, rank: usize }

pub struct Lora {
    pub layers: Vec<Layer>,
    pub z: Ptr,
    pub scale: f32,
    pub rank: usize,
    pub vram: usize,
}
unsafe impl Send for Lora {}
unsafe impl Sync for Lora {}

fn text<'a>(g: &'a Gguf, key: &str) -> Option<&'a str> {
    match g.meta.get(key) { Some(Value::Str(v)) => std::str::from_utf8(v).ok(), _ => None }
}
/// Layer and place of a tensor like blk.7.attn_q.weight.lora_a, and whether it is the A of its pair.
fn whose(name: &str) -> Option<(usize, usize, bool)> {
    let (layer, rest) = name.strip_prefix("blk.")?.split_once('.')?;
    let (matrix, half) = rest.split_once(".weight.lora_")?;
    Some((layer.parse().ok().filter(|&l| l < LAYERS)?, PLACES.iter().position(|p| p.name == matrix)?, match half { "a" => true, "b" => false, _ => return None }))
}
/// Checks that this is an adapter for this model; what its weights are multiplied by, besides the rank.
fn alpha(g: &Gguf, path: &Path) -> Result<f32, String> {
    if text(g, "general.architecture") != Some("muse-glimmer") {
        return Err(format!("{}: this LoRA adapter is not for Muse Glimmer 1.5 (general.architecture)", path.display()));
    }
    if text(g, "general.type") != Some("adapter") || text(g, "adapter.type") != Some("lora") {
        return Err(format!("{}: expected a LoRA adapter (general.type = adapter, adapter.type = lora)", path.display()));
    }
    let alpha = match g.meta.get("adapter.lora.alpha") {
        Some(Value::Float(x)) => *x as f32,
        Some(Value::Int(x)) => *x as f32,
        None => 1.0,
        Some(_) => return Err("adapter.lora.alpha must be a number".into()),
    };
    if !alpha.is_finite() || alpha <= 0.0 { return Err("adapter.lora.alpha must be positive and finite".into()); }
    Ok(alpha)
}
/// Whether the file is an adapter for this model, for the page.
pub fn fits(path: &Path) -> bool { Gguf::open(path).is_ok_and(|g| alpha(&g, path).is_ok()) }

impl Lora {
    /// Checks the adapter and reads its weights into RAM.
    pub fn prepare(path: &Path, user_scale: f32) -> Result<Prepared, String> {
        if path.is_dir() { return Err(format!("{}: --lora needs a GGUF adapter file, not a folder", path.display())); }
        if !path.is_file() { return Err(format!("{}: --lora adapter file not found", path.display())); }
        if !user_scale.is_finite() || user_scale < 0.0 { return Err("--lora-scale must be non-negative and finite".into()); }
        let g = Gguf::open(path)?;
        let alpha = alpha(&g, path)?;
        let mut pairs: Vec<(usize, usize)> = vec![];
        for name in g.tensors.keys() {
            let Some((layer, p, first)) = whose(name) else {
                return Err(format!("this LoRA adapter changes {name}; for Muse Glimmer 1.5 that is not possible here, only {}", PLACES.iter().map(|p| p.name).collect::<Vec<_>>().join(", ")));
            };
            let other = format!("blk.{layer}.{}.weight.lora_{}", PLACES[p].name, if first { "b" } else { "a" });
            if !g.tensors.contains_key(&other) { return Err(format!("this LoRA adapter has {name}, but not {other}")); }
            if first { pairs.push((layer, p)); }
        }
        if pairs.is_empty() { return Err(format!("{}: this LoRA adapter is empty", path.display())); }
        pairs.sort_unstable();
        let (mut raw, mut slices, mut stage) = (vec![], vec![], Aligned::new());
        let mut rank = 0;
        for (layer, p) in pairs {
            let Place { name, k, n, .. } = PLACES[p];
            let a = g.tensor(&format!("blk.{layer}.{name}.weight.lora_a"))?;
            let r = a.dims.get(1).copied().unwrap_or(0);
            if r == 0 || r > MOST { return Err(format!("this LoRA adapter has rank {r}; 1 to {MOST} are possible")); }
            // one scale for the whole adapter
            if rank != 0 && r != rank { return Err(format!("this LoRA adapter has matrices of rank {rank} and {r}; they have to be the same")); }
            rank = r;
            let mut read = |half: &str, dims: [usize; 2]| -> Result<Vec<u8>, String> {
                let name = format!("blk.{layer}.{name}.weight.lora_{half}");
                let t = g.tensor(&name)?;
                if t.ty != F16 || t.dims != dims { return Err(format!("{name}: expected F16 {dims:?}, found type {} {:?}", t.ty, t.dims)); }
                Ok(g.read(t, 0, t.count(), &mut stage)?[..dims[0] * dims[1] * 2].to_vec())
            };
            let (a, b) = (read("a", [k, r])?, read("b", [r, n])?);
            for from in (0..r).step_by(RANK) {
                let (at, rows) = (raw.len(), (r - from).min(RANK));
                let (mut sa, mut sb) = slice(&a, &b, (k, n, r), from, rows);
                tile_a(&mut sa, 0, k);
                slices.push((layer, p, at, at + sa.len()));
                raw.append(&mut sa);
                raw.append(&mut sb);
            }
        }
        let scale = alpha / rank as f32 * user_scale;
        if !scale.is_finite() { return Err("--lora-scale gives a non-finite adapter scale".into()); }
        Ok(Prepared { raw, slices, scale, rank })
    }

    /// Sends the prepared weights to VRAM.
    pub fn upload(p: Prepared) -> Result<Lora, String> {
        let Prepared { raw, slices, scale, rank } = p;
        hip::bind_thread();
        let base = hip::try_malloc(raw.len()).map_err(|e| format!("not enough VRAM for the LoRA adapter: {e}"))?;
        let stream = Stream::new();
        stream.copy_h2d(base, raw.as_ptr(), raw.len());
        stream.sync();
        let mut layers: Vec<Layer> = (0..LAYERS).map(|_| Default::default()).collect();
        for (layer, p, a, b) in slices { layers[layer][p].push(Pair { a: base + a as Ptr, b: base + b as Ptr }); }
        Ok(Lora { layers, z: 0, scale, rank, vram: raw.len() })
    }
    /// The matrices it changes.
    pub fn names(&self) -> String { (0..PLACES.len()).filter(|&p| self.layers.iter().any(|l| !l[p].is_empty())).map(|p| PLACES[p].name).collect::<Vec<_>>().join(", ") }
}

/// Rows `from`.. of A [r][k] and the same columns of B [n][r], `rows` of them, the rest up to RANK zeros.
fn slice(a: &[u8], b: &[u8], (k, n, r): (usize, usize, usize), from: usize, rows: usize) -> (Vec<u8>, Vec<u8>) {
    let (mut sa, mut sb) = (vec![0u8; RANK * k * 2], vec![0u8; n * RANK * 2]);
    sa[..rows * k * 2].copy_from_slice(&a[from * k * 2..][..rows * k * 2]);
    for i in 0..n { sb[i * RANK * 2..][..rows * 2].copy_from_slice(&b[(i * r + from) * 2..][..rows * 2]); }
    (sa, sb)
}
/// A [16][K] -> [K / TILE][16][TILE]: one column block of all 16 rows lies together.
pub fn tile_a(buf: &mut [u8], at: usize, k: usize) {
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
    fn tensors_find_their_place() {
        assert_eq!(whose("blk.7.attn_q.weight.lora_a"), Some((7, 0, true)));
        assert_eq!(whose("blk.51.ffn_down.weight.lora_b"), Some((51, 5, false)));
        for bad in ["blk.52.attn_q.weight.lora_a", "blk.0.ffn_gate.weight.lora_a", "blk.0.attn_q.weight", "blk.0.attn_q.weight.lora_c", "output.weight.lora_a"] { assert_eq!(whose(bad), None, "{bad}"); }
        // those that are calculated together lie one after the other and fill a token's results
        assert_eq!(PLACES[QKGV_PLACES].iter().fold(0, |at, p| { assert_eq!((p.at, p.stride), (at, QKGV)); at + p.n }), QKGV);
    }
    #[test]
    fn a_higher_rank_is_cut_into_slices() {
        let (k, n, r) = (32usize, 3usize, 20usize);
        let bytes = |len: usize, from: u16| (0..len as u16).flat_map(|i| (from + i).to_le_bytes()).collect::<Vec<u8>>();
        let at = |b: &[u8], i: usize| u16::from_le_bytes([b[i * 2], b[i * 2 + 1]]) as usize;
        let (a, b) = (bytes(r * k, 1), bytes(n * r, 1));
        let mut seen = 0;
        for from in (0..r).step_by(RANK) {
            let rows = (r - from).min(RANK);
            let (sa, sb) = slice(&a, &b, (k, n, r), from, rows);
            for c in 0..RANK {
                for j in 0..k { assert_eq!(at(&sa, c * k + j), if c < rows { (from + c) * k + j + 1 } else { 0 }); }
                for i in 0..n { assert_eq!(at(&sb, i * RANK + c), if c < rows { i * r + from + c + 1 } else { 0 }); }
            }
            seen += rows;
        }
        assert_eq!(seen, r);
    }    #[test]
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
