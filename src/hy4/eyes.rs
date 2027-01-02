// Hy4.1 flash's picture reader: a 27-layer ViT (width 1152, 16 heads of 72, FFN 4304, patch 16) in its own mmproj file.
// Weights stay in host RAM, the layers stream through VRAM one at a time, and the projector merges 2x2 patches into 3072-wide tokens
// with one learned image_newline row per image row.
use super::model::H;
use crate::picture::{MulQ8, MulQ8Beside};
use crate::gguf::{self, Aligned, Gguf};
use crate::hip::{self, Event, Ferry, Kernel, Module, Ptr, Stream};
use crate::mem;
use crate::picture::{each_chunk, EyesMemory, Kind, Picture, Reader, HY_PATCH};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::sync::Mutex;

const D: usize = 1152;
const WIDE: usize = 4 * H;
const F: usize = 4304;
const FP: usize = 4320;
const HEADS: usize = 16;
const HD: usize = 72;
const VK: usize = 128;
const VSPLIT: usize = HEADS * VK;
const LAYERS: usize = 27;
const PX: usize = 3 * HY_PATCH * HY_PATCH;
const QUERIES: usize = 256;
const PART: usize = 1024;
const MLP: usize = 2048;
const GRID_SIDE: usize = 128;
const GRID_ROWS: usize = GRID_SIDE * GRID_SIDE;
const PROJ: usize = 4 * D;
const MM2_N: usize = H;
const MM0_W_BYTES: usize = PROJ * PROJ * 4;
const MM0_B_BYTES: usize = PROJ * 4;
const MM2_W_BYTES: usize = MM2_N * PROJ * 4;
const MM2_B_BYTES: usize = MM2_N * 4;
const PATCH_W_BYTES: usize = D * PX * 4;
const PATCH_B_BYTES: usize = D * 4;

type Part = (&'static str, usize, usize);
const PARTS: [Part; 4] = [("qkv", D, 3 * D), ("attn_out", D, D), ("ffn_up", D, F), ("ffn_down", F, D)];
const fn full(n: usize) -> usize { n.next_multiple_of(32) }
const fn part_bytes(p: Part) -> usize { full(p.1) * full(p.2) * 2 + full(p.2) * 4 }
const LAYER: usize = part_bytes(PARTS[0]) + part_bytes(PARTS[1]) + part_bytes(PARTS[2]) + part_bytes(PARTS[3]) + 4 * D * 4;
const fn max4(a: usize, b: usize, c: usize, d: usize) -> usize {
    let ab = if a > b { a } else { b };
    let cd = if c > d { c } else { d };
    if ab > cd { ab } else { cd }
}
const STAGE: usize = max4(LAYER, MM0_W_BYTES + MM0_B_BYTES, MM2_W_BYTES + MM2_B_BYTES, PATCH_W_BYTES + PATCH_B_BYTES).next_multiple_of(4096);

#[repr(C)] #[derive(Clone, Copy)] struct Norm { x: Ptr, w: Ptr, y: Ptr, n: i32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct Rms { x: Ptr, w: Ptr, y: Ptr, n: i32, rows: i32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct Mul { w: Ptr, x: Ptr, add: Ptr, y: Ptr, t: i32, k: i32, n: i32, gelu: i32, bias: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Split { x: Ptr, q: Ptr, k: Ptr, v: Ptr, n: i32, np: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Look { q: Ptr, k: Ptr, v: Ptr, s: Ptr, p: Ptr, z: Ptr, part: Ptr, o: Ptr, n: i32, np: i32, q0: i32, cnt: i32, parts: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Act { x: Ptr, exact: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Gather { x: Ptr, y: Ptr, cells: i32, ow: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Add2 { y: Ptr, x: Ptr, n: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Mm { w: Ptr, x: Ptr, bias: Ptr, y: Ptr, t: i32, k: i32, n: i32 }

pub struct Eyes {
    w: *mut u8,
    locked: bool,
    patch_w: Vec<f32>,
    patch_b: Vec<f32>,
    places: Vec<f32>,
    pre_norm: Vec<f32>,
    mm0_w: Vec<f32>,
    mm0_b: Vec<f32>,
    mm2_w: Vec<f32>,
    mm2_b: Vec<f32>,
    newline: Vec<f32>,
    eps: f32,
    k: Kernels,
    /// of every layer, which of PARTS lie as in a Q8_0 file: whole numbers and their scales, see eyesq8.h
    whole: Vec<[bool; 4]>,
}
unsafe impl Send for Eyes {}
#[derive(Clone, Copy)]
struct Kernels { norm: Kernel, rms: Kernel, gemm: Kernel, gemm_q8: Kernel, split: Kernel, dot: Kernel, soft: Kernel, val: Kernel, sum: Kernel, act: Kernel, add2: Kernel, gather: Kernel, mm: Kernel }

/// Bilinear resampling of the learned 128 x 128 place grid to the patch grid `out_w` x `out_h` patches, as mtmd-subcontext.cpp:
/// `sx = (out_w + 0.1) / 128`, `sy = (out_h + 0.1) / 128`, pixel-centre align_corners=False.
pub fn resample_positions(table: &[f32], out_w: usize, out_h: usize) -> Vec<f32> {
    assert_eq!(table.len(), GRID_ROWS * D);
    let mut out = vec![0f32; out_w * out_h * D];
    let n = GRID_SIDE as i32;
    let sx = (out_w as f32 + 0.1) / GRID_SIDE as f32;
    let sy = (out_h as f32 + 0.1) / GRID_SIDE as f32;
    for y in 0..out_h {
        let fy = (y as f32 + 0.5) / sy - 0.5;
        let mut y0 = fy.floor() as i32;
        let mut y1 = y0 + 1;
        y0 = y0.clamp(0, n - 1);
        y1 = y1.clamp(0, n - 1);
        let wy1 = (fy - y0 as f32).clamp(0.0, 1.0);
        let wy0 = 1.0 - wy1;
        for x in 0..out_w {
            let fx = (x as f32 + 0.5) / sx - 0.5;
            let mut x0 = fx.floor() as i32;
            let mut x1 = x0 + 1;
            x0 = x0.clamp(0, n - 1);
            x1 = x1.clamp(0, n - 1);
            let wx1 = (fx - x0 as f32).clamp(0.0, 1.0);
            let wx0 = 1.0 - wx1;
            let (w00, w01, w10, w11) = (wy0 * wx0, wy0 * wx1, wy1 * wx0, wy1 * wx1);
            let at = |yy: i32, xx: i32| ((yy as usize * GRID_SIDE + xx as usize) * D) as usize;
            let (s00, s01, s10, s11) = (at(y0, x0), at(y0, x1), at(y1, x0), at(y1, x1));
            let dst = &mut out[(y * out_w + x) * D..][..D];
            for c in 0..D {
                dst[c] = w00 * table[s00 + c] + w01 * table[s01 + c] + w10 * table[s10 + c] + w11 * table[s11 + c];
            }
        }
    }
    out
}

impl Eyes {
    /// Hands out the working memory for `n` patches from `at` on; returns it and where it ends.
    fn lay(at: Ptr, n: usize) -> ([Ptr; 12], Ptr) {
        let np = n.next_multiple_of(32);
        let split = np * VSPLIT * 4;
        let ta = (n * 3 * D * 4).max(n.min(MLP) * FP * 4);
        let mut at = at;
        let sizes = [STAGE, STAGE, n * D * 4, n * D * 4, split, split, split, ta,
            HEADS * QUERIES * np * 4, HEADS * QUERIES * np * 4, HEADS * QUERIES * 4,
            HEADS * QUERIES * np.div_ceil(PART) * VK * 4];
        let p = sizes.map(|x| { let q = at; at += x.next_multiple_of(4096) as Ptr; q });
        (p, at)
    }
}

/// Rows `first` and on of the matrix at `dest`, which has `all` rows of `k` columns, both with what fills them up to whole tiles.
struct MatJob { name: String, dest: usize, k: usize, rows: usize, first: usize, all: usize }

impl Reader for Eyes {
    fn load(file: &Path, _: EyesMemory) -> Result<Eyes, String> {
        let g = Gguf::open(file)?;
        let int = |k: &str| g.int(&format!("clip.vision.{k}")).unwrap_or(-1) as usize;
        if (int("block_count"), int("embedding_length"), int("feed_forward_length"), int("attention.head_count"), int("patch_size"), int("spatial_merge_size"), int("projection_dim")) != (LAYERS, D, F, HEADS, HY_PATCH, 2, H)
            || int("image_min_pixels") != 4096 || int("image_max_pixels") != 4_194_304 || Kind::of(&g) != Some(Kind::Hy) {
            return Err(format!("{} is not the picture reader of Hy4.1 flash", file.display()));
        }
        let floats = |name: &str, ty: u32, dims: &[usize], n: usize| -> Result<Vec<f32>, String> {
            let t = g.tensor(name)?;
            if !t.dims.iter().copied().eq(dims.iter().copied()) || t.ty != ty || t.count() != n {
                return Err(format!("{name}: expected type {ty} dims {dims:?}, found type {} {:?}", t.ty, t.dims));
            }
            Ok(g.floats(name)?)
        };
        let patch_w = floats("v.patch_embd.weight", gguf::F32, &[HY_PATCH, HY_PATCH, 3, D], D * PX)?;
        let patch_b = floats("v.patch_embd.bias", gguf::F32, &[D], D)?;
        let places = floats("v.position_embd.weight", gguf::F32, &[D, GRID_ROWS], D * GRID_ROWS)?;
        let pre_norm = floats("mm.pre_norm.weight", gguf::F32, &[D], D)?;
        let mm0_w = floats("mm.0.weight", gguf::F32, &[2, 2, D, PROJ], PROJ * PROJ)?;
        let mm0_b = floats("mm.0.bias", gguf::F32, &[PROJ], PROJ)?;
        let mm2_w = floats("mm.2.weight", gguf::F32, &[1, 1, PROJ, MM2_N], MM2_N * PROJ)?;
        let mm2_b = floats("mm.2.bias", gguf::F32, &[MM2_N], MM2_N)?;
        let newline = floats("v.image_newline", gguf::F32, &[MM2_N], MM2_N)?;

        let size = (LAYERS * LAYER).next_multiple_of(4096);
        let w = mem::big_host(size)?;
        let locked = mem::lock(w, 1, size, 256 << 20) == 1;
        unsafe { std::ptr::write_bytes(w, 0, size) };
        let put = |at: usize, v: &[f32]| unsafe { std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, w.add(at), v.len() * 4) };
        let mut jobs: Vec<MatJob> = vec![];
        let mut whole = vec![[false; 4]; LAYERS];
        let mut add_mat = |l: usize, part: usize, tensor: &str, dest: usize, first: usize| -> Result<(), String> {
            let (_, k, n) = PARTS[part];
            let (name, rows) = (format!("v.blk.{l}.{tensor}.weight"), if part == 0 { D } else { n }); // part 0 is three matrices, one below the other
            let t = g.tensor(&name)?;
            let q8 = t.ty == gguf::Q8_0;
            if !q8 && ![gguf::BF16, gguf::F16].contains(&t.ty) || t.dims.as_slice() != [k, rows] { return Err(format!("{name}: expected BF16, F16 or Q8_0 [{k}, {rows}], found type {} {:?}", t.ty, t.dims)); }
            if first > 0 && whole[l][part] != q8 { return Err(format!("{name}: queries, keys and values of a layer have different types")); }
            whole[l][part] = q8;
            jobs.push(MatJob { name, dest, k, rows, first, all: full(n) });
            Ok(())
        };
        for l in 0..LAYERS {
            let base = l * LAYER;
            let n = |s: &str| format!("v.blk.{l}.{s}");
            let mut at = base;
            // q, k, v become one [3D][D] matrix; rows are output rows, contiguous D values each.
            for (i, which) in ["attn_q", "attn_k", "attn_v"].iter().enumerate() {
                add_mat(l, 0, which, at, i * D)?;
                let b = floats(&n(&format!("{which}.bias")), gguf::F32, &[D], D)?;
                put(at + full(D) * full(3 * D) * 2 + i * D * 4, &b);
            }
            at += part_bytes(PARTS[0]);
            add_mat(l, 1, "attn_out", at, 0)?;
            put(at + full(D) * full(D) * 2, &floats(&n("attn_out.bias"), gguf::F32, &[D], D)?);
            at += part_bytes(PARTS[1]);
            add_mat(l, 2, "ffn_up", at, 0)?;
            put(at + full(D) * full(F) * 2, &floats(&n("ffn_up.bias"), gguf::F32, &[F], F)?);
            at += part_bytes(PARTS[2]);
            add_mat(l, 3, "ffn_down", at, 0)?;
            put(at + full(F) * full(D) * 2, &floats(&n("ffn_down.bias"), gguf::F32, &[D], D)?);
            at += part_bytes(PARTS[3]);
            for (i, name) in ["ln1.weight", "ln1.bias", "ln2.weight", "ln2.bias"].iter().enumerate() {
                put(at + i * D * 4, &floats(&n(name), gguf::F32, &[D], D)?);
            }
        }
        jobs.sort_by_key(|j| g.tensor(&j.name).unwrap().off);
        let (next, err, to) = (AtomicUsize::new(0), Mutex::new(None), w as usize);
        std::thread::scope(|s| for _ in 0..8 {
            s.spawn(|| {
                let mut buf = Aligned::new();
                while let Some(j) = jobs.get(next.fetch_add(1, Relaxed)) {
                    let t = g.tensor(&j.name).unwrap();
                    let (row, room) = (full(j.k) * 2, full(j.k) * j.all * 2);
                    let done = g.read(t, 0, j.rows * j.k, &mut buf).and_then(|d| {
                        if t.ty == gguf::Q8_0 {
                            // each thread writes rows of its own; what does not fill a whole tile stays 0
                            unsafe { crate::picture::unpack_q8(d, j.k, j.first, j.all, (to + j.dest) as *mut u8) };
                            return Ok(());
                        }
                        let d = crate::picture::as_bf16(d, t.ty, &j.name)?;
                        debug_assert!((j.first + j.rows) * row <= room);
                        for (r, x) in d.chunks_exact(j.k * 2).enumerate() { unsafe { std::ptr::copy_nonoverlapping(x.as_ptr(), (to + j.dest + (j.first + r) * row) as *mut u8, x.len()); } }
                        Ok(())
                    });
                    if let Err(e) = done { *err.lock().unwrap() = Some(e); break; }
                }
            });
        });
        if let Some(e) = err.into_inner().unwrap() { return Err(e); }
        let module = Module::load(hip::gpu().hy4())?;
        let k = |n: &str| module.get(n);
        let k = Kernels { norm: k("hv_norm"), rms: k("d_rms_norm"), gemm: k("v_gemm"), gemm_q8: k("v_gemm_q8"), split: k("hv_split"), dot: k("v_dot"), soft: k("v_soft"), val: k("v_val"), sum: k("hv_sum"), act: k("hv_act"), add2: k("hv_add2"), gather: k("hv_gather"), mm: k("hv_mm_f32") };
        std::mem::forget(module);
        let eps = match g.meta.get("clip.vision.attention.layer_norm_epsilon") { Some(gguf::Value::Float(f)) => *f as f32, _ => 1e-5 };
        Ok(Eyes { w, locked, patch_w, patch_b, places, pre_norm, mm0_w, mm0_b, mm2_w, mm2_b, newline, eps, k, whole })
    }

    fn room(p: &Picture) -> usize { Self::lay(0, p.fine.0 * p.fine.1).1 as usize }

    fn read(&mut self, pic: &Picture, at: Ptr, main: Stream, copy: Stream, ferry: &Ferry) -> Result<(), String> {
        if pic.seen().is_some() { return Ok(()); }
        let (ow, oh) = (pic.gw, pic.gh);
        let (pw, ph) = pic.fine;
        assert_eq!((pw, ph), (ow * 2, oh * 2), "Hy4 picture grid is not the expected 2x2 merge");
        let n = pw * ph;
        let np = n.next_multiple_of(32);
        let cells = n / 4;
        let px = pic.take_patches();
        assert_eq!(px.len(), n * PX, "Hy4 picture patch count");
        let k = &self.k;
        let ([wa, wb, x, h, q, kk, v, ta, s, p, z, part], _) = Self::lay(at, n);
        let g = |n: usize, per: usize| n.div_ceil(per) as u32;
        let fetch = |to: Ptr, from: usize, len: usize| {
            let from = unsafe { self.w.add(from) } as *const u8;
            if self.locked { copy.copy_h2d(to, from, len); } else { ferry.copy_h2d(&copy, to, from, len); }
        };
        main.zero(v, np * VSPLIT * 4);
        // Patch embedding: pixels -> x, then the learned places.
        main.copy_h2d(q, px.as_ptr() as _, px.len() * 4);
        main.copy_h2d(wa, self.patch_w.as_ptr() as _, PATCH_W_BYTES);
        main.copy_h2d(wa + PATCH_W_BYTES as Ptr, self.patch_b.as_ptr() as _, PATCH_B_BYTES);
        main.launch(k.mm, (g(n, 16), g(D, 16)), 256, &Mm { w: wa, x: q, bias: wa + PATCH_W_BYTES as Ptr, y: x, t: n as i32, k: PX as i32, n: D as i32 });
        let places = resample_positions(&self.places, pw, ph);
        main.copy_h2d(q, places.as_ptr() as _, places.len() * 4);
        main.launch(k.add2, (g(n * D, 256), 1), 256, &Add2 { y: x, x: q, n: (n * D) as i32 });
        main.sync();
        let norm = |w: Ptr, y: Ptr| main.launch(k.norm, (n as u32, 1), 128, &Norm { x, w, y, n: D as i32, eps: self.eps });
        let mul = |l: usize, part: usize, w: Ptr, t: usize, x: Ptr, y: Ptr, add: Ptr| {
            let (m, groups) = (PARTS[part], (g(t, 128), g(full(PARTS[part].2), 128)));
            let (i, o) = (full(m.1), full(m.2));
            let bias = w + (i * o * 2) as Ptr;
            if self.whole[l][part] { return main.launch(k.gemm_q8, groups, 256, &MulQ8Beside { m: MulQ8 { w, s: w + (i * o) as Ptr, x, add, y, t: t as i32, k: i as i32, n: o as i32, gelu: 0 }, bias, ystride: o as i32, ycol: 0 }); }
            main.launch(k.gemm, groups, 256, &Mul { w, x, add, y, t: t as i32, k: i as i32, n: o as i32, gelu: 0, bias });
        };
        let act = |x: Ptr, count: usize, exact: bool| main.launch(k.act, (g(count, 1024), 1), 256, &Act { x, exact: exact as i32 });
        let (ready, done) = ([Event::new(), Event::new()], [Event::new(), Event::new()]);
        for l in 0..LAYERS {
            let (i, w) = (l % 2, [wa, wb][l % 2]);
            copy.wait_event(done[i]);
            fetch(w, l * LAYER, LAYER);
            copy.record(ready[i]);
            main.wait_event(ready[i]);
            let mut mat_at = w;
            let mat: [Ptr; 4] = PARTS.map(|m| { let p = mat_at; mat_at += part_bytes(m) as Ptr; p });
            norm(mat_at, h);
            mul(l, 0, mat[0], n, h, ta, 0);
            main.launch(k.split, (n as u32, 1), 256, &Split { x: ta, q, k: kk, v, n: n as i32, np: np as i32 });
            for q0 in (0..n).step_by(QUERIES) {
                let cnt = QUERIES.min(n - q0);
                let a = Look { q, k: kk, v, s, p, z, part, o: h, n: n as i32, np: np as i32, q0: q0 as i32, cnt: cnt as i32, parts: np.div_ceil(PART) as i32 };
                main.launch(k.dot, ((HEADS * QUERIES / 128) as u32, g(n, 128)), 256, &a);
                main.launch(k.soft, (cnt as u32, HEADS as u32), 256, &a);
                main.launch(k.val, ((HEADS * QUERIES / 128) as u32, a.parts as u32), 256, &a);
                main.launch(k.sum, (cnt as u32, HEADS as u32), 128, &a);
            }
            mul(l, 1, mat[1], n, h, 0, x);
            norm(mat_at + (2 * D * 4) as Ptr, h);
            for o in (0..n).step_by(MLP) {
                let (c, off) = (MLP.min(n - o), (o * D * 4) as Ptr);
                mul(l, 2, mat[2], c, h + off, ta, 0);
                act(ta, c * FP, false);
                mul(l, 3, mat[3], c, ta, 0, x + off);
            }
            main.record(done[i]);
        }
        main.sync();
        copy.sync();
        // mm.pre_norm is RMSNorm over the 1152-wide ViT rows, then 2x2 merge, F32 mm.0, erf GELU, F32 mm.2.
        main.copy_h2d(wa, self.pre_norm.as_ptr() as _, D * 4);
        main.launch(k.rms, (n as u32, 1), 256, &Rms { x, w: wa, y: h, n: D as i32, rows: n as i32, eps: 1e-5 });
        main.launch(k.gather, (cells as u32, 1), 256, &Gather { x: h, y: ta, cells: cells as i32, ow: ow as i32 });
        main.copy_h2d(wa, self.mm0_w.as_ptr() as _, MM0_W_BYTES);
        main.copy_h2d(wa + MM0_W_BYTES as Ptr, self.mm0_b.as_ptr() as _, MM0_B_BYTES);
        main.launch(k.mm, (g(cells, 16), g(PROJ, 16)), 256, &Mm { w: wa, x: ta, bias: wa + MM0_W_BYTES as Ptr, y: x, t: cells as i32, k: PROJ as i32, n: PROJ as i32 });
        act(x, cells * PROJ, true);
        main.copy_h2d(wa, self.mm2_w.as_ptr() as _, MM2_W_BYTES);
        main.copy_h2d(wa + MM2_W_BYTES as Ptr, self.mm2_b.as_ptr() as _, MM2_B_BYTES);
        main.launch(k.mm, (g(cells, 16), g(MM2_N, 16)), 256, &Mm { w: wa, x, bias: wa + MM2_W_BYTES as Ptr, y: h, t: cells as i32, k: PROJ as i32, n: MM2_N as i32 });
        let mut out = vec![0f32; cells * MM2_N];
        main.sync();
        main.copy_d2h(out.as_mut_ptr() as _, h, out.len() * 4);
        main.sync();
        let mut seen = Vec::with_capacity((ow + 1) * oh * MM2_N);
        for y in 0..oh {
            for x in 0..ow { seen.extend_from_slice(&out[(y * ow + x) * MM2_N..][..MM2_N]); }
            seen.extend_from_slice(&self.newline);
        }
        for e in ready.into_iter().chain(done) { e.free(); }
        pic.set_seen(seen);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn resamples_positions_with_mtmd_convention() {
        // Each place holds its own index; check grid size and the bilinear corners / interior against the formula.
        let table: Vec<f32> = (0..GRID_ROWS * D).map(|i| (i / D) as f32).collect();
        let out = resample_positions(&table, 4, 2);
        assert_eq!(out.len(), 8 * D);
        let at = |x: usize, y: usize| out[(y * 4 + x) * D];
        let fx = |x: usize| (x as f32 + 0.5) / ((4.0 + 0.1) / 128.0) - 0.5;
        let fy = |y: usize| (y as f32 + 0.5) / ((2.0 + 0.1) / 128.0) - 0.5;
        assert!(fx(0) > 15.0 && fy(0) > 29.0);
        let f = |x: usize, y: usize| {
            let (x0, y0) = (fx(x).floor() as usize, fy(y).floor() as usize);
            let (x1, y1) = ((x0 + 1).min(GRID_SIDE - 1), (y0 + 1).min(GRID_SIDE - 1));
            let (wx1, wy1) = (fx(x) - x0 as f32, fy(y) - y0 as f32);
            let (wx0, wy0) = (1.0 - wx1, 1.0 - wy1);
            wy0 * wx0 * (y0 * GRID_SIDE + x0) as f32 + wy0 * wx1 * (y0 * GRID_SIDE + x1) as f32
                + wy1 * wx0 * (y1 * GRID_SIDE + x0) as f32 + wy1 * wx1 * (y1 * GRID_SIDE + x1) as f32
        };
        assert!((at(1, 0) - f(1, 0)).abs() < 0.01, "{} vs {}", at(1, 0), f(1, 0));
        assert!((at(3, 1) - f(3, 1)).abs() < 0.05);
        // The grid uses (out+0.1)/128 rather than align_corners=True's (out-1)/127.
        assert!((at(3, 1) - 24.0).abs() > 100.0);
    }
}
