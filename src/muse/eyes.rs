// Muse Glimmer 1.5's picture reader: a 50-layer transformer in a file of its own (mmproj-*.gguf) that turns every 28 x 28 pixels into the
// input of one token. Its 3.6 GiB (1.9 in Q8_0) stay in page-locked RAM and stream through the GPU layer by layer while a picture is read. All
// values between the layers are f32. The layout follows the model's own code (transformers): since 1.5 the learned places lie row by row.
use super::model::H;
use crate::gguf::{self, Aligned, Gguf};
use crate::hip::{self, Event, Ferry, Kernel, Module, Ptr, Stream};
use crate::mem;
use crate::picture::{each_chunk, unpack_q8, EyesMemory, Kind, MulQ8, MulQ8Beside, MUSE_PATCH as PATCH, Picture, Reader};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::sync::Mutex;

const D: usize = 1536;
const F: usize = 8960;
const HEADS: usize = 16;
const HD: usize = 96;
const LAYERS: usize = 50;
const SIDE: usize = 32; // the learned places form a square; most layers look at squares of the same size only
const PX: usize = 3 * PATCH * PATCH;
const FREQS: usize = HD / 4;
const QUERIES: usize = 128; // patches per attention batch, or more where they look at few
const SQUARE: usize = SIDE * SIDE;
const PART: usize = 1024; // patches they look at per workgroup
const WIDE: usize = 1024; // patches per pass of the wide layers

#[repr(C)] #[derive(Clone, Copy)] struct Norm { x: Ptr, w: Ptr, y: Ptr, n: i32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct Mul { w: Ptr, x: Ptr, add: Ptr, y: Ptr, t: i32, k: i32, n: i32, gelu: i32, bias: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Split { x: Ptr, rot: Ptr, place: Ptr, q: Ptr, k: Ptr, v: Ptr, t0: i32, gw: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Look { q: Ptr, k: Ptr, v: Ptr, s: Ptr, p: Ptr, z: Ptr, part: Ptr, o: Ptr, n: i32, np: i32, q0: i32, cnt: i32, parts: i32, most: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Sum { part: Ptr, z: Ptr, o: Ptr, order: Ptr, parts: i32, most: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Fold { x: Ptr, y: Ptr, gw: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Act { x: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct QMul { w: Ptr, x: Ptr, add: Ptr, y: Ptr, bias: Ptr, t: i32, k: i32, n: i32, fmt: i32, ystride: i32, ycol: i32 }
/// How a matrix lies in RAM and VRAM. BF: bf16, also made from F16. Q8 and Q4: Q8_0 and Q4_1 as in the file; `v_mul_q` rounds these
/// weights to bf16. Q8_OWN: Q8_0 as `unpack_q8` lays it, for `v_gemm_q8`, which multiplies with the file's weights themselves.
const BF: i32 = 0;
const Q8: i32 = 1;
const Q4: i32 = 2;
const Q8_OWN: i32 = 3;
const fn weight_bytes(fmt: i32, k: usize, n: usize) -> usize { match fmt { BF => k * n * 2, Q4 => k / 32 * 20 * n, _ => k / 32 * 34 * n } }
#[derive(Clone, Copy, Default)] struct QPart { fmt: i32, w: usize, bias: usize, k: usize, n: usize, ycol: usize }
struct Quant { parts: [QPart; 6], norms: usize }
/// (name, inputs, outputs, column of queries in the 3D-wide output of the first three)
const QSLOTS: [(&str, usize, usize, usize); 6] = [("attn_q", D, D, 0), ("attn_k", D, D, D), ("attn_v", D, D, 2 * D), ("attn_out", D, D, 0), ("ffn_up", D, F, 0), ("ffn_down", F, D, 0)];

/// (name, inputs, outputs): bf16 weights, then f32 numbers to add.
type Part = (&'static str, usize, usize);
const PARTS: [Part; 4] = [("", D, 3 * D), ("attn_out", D, D), ("ffn_up", D, F), ("ffn_down", F, D)]; // the first: queries, keys, values
const ENDS: [Part; 3] = [("mm.0", 4 * D, 4096), ("mm.1", 4096, 4096), ("mm.2", 4096, H)]; // these add nothing
const fn bytes(p: Part) -> usize { p.1 * p.2 * 2 + p.2 * 4 }
/// Matrices and what they add, one after another, then the two norms.
const LAYER: usize = bytes(PARTS[0]) + bytes(PARTS[1]) + bytes(PARTS[2]) + bytes(PARTS[3]) + 4 * D * 4;
const TAIL: usize = bytes(ENDS[0]) + bytes(ENDS[1]) + bytes(ENDS[2]) + 2 * D * 4;
/// Working memory that is enough for every picture, also for the widest: a strip of 4096 x 1 tokens takes 1250.4 MiB.
pub const MOST: usize = 1251 << 20;
fn whole_picture(layer: usize) -> bool { layer % 4 == 3 || layer + 1 == LAYERS }

/// Patches that look at each other: where their numbers begin, how many they are, the same filled up to whole 32, and where they stand
/// in `order`.
#[repr(C)] #[derive(Clone, Copy, PartialEq, Debug)] struct Place { at: i32, n: i32, np: i32, i: i32 }
/// A picture cut into squares of `side` patches: every patch's place, the patches square by square, and the squares.
fn squares(gw: usize, gh: usize, side: usize) -> (Vec<Place>, Vec<u32>, Vec<Place>) {
    let (mut place, mut order, mut all, mut at) = (vec![Place { at: 0, n: 0, np: 0, i: 0 }; gw * gh], vec![], vec![], 0);
    for y0 in (0..gh).step_by(side) { for x0 in (0..gw).step_by(side) {
        let (w, h) = (side.min(gw - x0), side.min(gh - y0));
        let s = Place { at: at as i32, n: (w * h) as i32, np: (w * h).next_multiple_of(32) as i32, i: order.len() as i32 };
        for i in 0..w * h { let t = (y0 + i / w) * gw + x0 + i % w; place[t] = Place { i: i as i32, ..s }; order.push(t as u32); }
        all.push(s);
        at += s.np as usize;
    } }
    (place, order, all)
}
/// The learned places for `gw` x `gh` patches, in a straight line between the middles of the square's cells; beyond them lie zeros.
fn learned(table: &[f32], gw: usize, gh: usize, x: usize, y: usize, out: &mut [f32]) {
    let on = |i: usize, n: usize| { let p = (i as f64 + 0.5) * SIDE as f64 / n as f64 - 0.5; let a = p.floor(); [(a as i64, 1.0 - (p - a)), (a as i64 + 1, p - a)] };
    for (py, fy) in on(y, gh) { for (px, fx) in on(x, gw) {
        let f = (fx * fy) as f32;
        if f == 0.0 || !(0..SIDE as i64).contains(&px) || !(0..SIDE as i64).contains(&py) { continue; }
        for (o, t) in out.iter_mut().zip(&table[(py as usize * SIDE + px as usize) * D..][..D]) { *o += t * f; }
    } }
}

/// Where everything of a file goes: the layers every `stride` bytes, then the last matrices and the last norm, `tail` bytes.
/// `quant` is None if all layers are in 16 bits: they lie as `PARTS` says.
struct Plan { quant: Option<Quant>, stride: usize, ends: [QPart; 3], tail: usize }
/// Made from the list of tensors alone. A file with its last matrices in Q8_0 has everything in Q8_0, and none of it is rounded. In the
/// makers' INT4 file they are in BF16, and its layers go through `v_mul_q`.
fn plan(g: &Gguf) -> Result<Plan, String> {
    let own = ENDS.iter().all(|p| g.tensor(&format!("{}.weight", p.0)).is_ok_and(|t| t.ty == gguf::Q8_0));
    let format = |name: &str, k: usize, n: usize| {
        let t = g.tensor(name)?;
        if t.dims.first() != Some(&k) || t.count() != k * n { return Err(format!("{name}: unexpected size")); }
        match t.ty { gguf::BF16 | gguf::F16 => Ok(BF), gguf::Q8_0 => Ok(if own { Q8_OWN } else { Q8 }), gguf::Q4_1 => Ok(Q4), ty => Err(format!("{name}: type {ty} is not supported in the picture reader of Muse Glimmer 1.5 30B")) }
    };
    let (mut parts, mut at, mut sixteen) = ([QPart::default(); 6], 0usize, true);
    for (part, &(name, k, n, ycol)) in parts.iter_mut().zip(&QSLOTS) {
        let fmt = format(&format!("v.blk.0.{name}.weight"), k, n)?;
        for l in 1..LAYERS {
            let name = format!("v.blk.{l}.{name}.weight");
            if format(&name, k, n)? != fmt { return Err(format!("{name}: not in the format of the first layer's")); }
        }
        let w = at.next_multiple_of(16);
        let bias = (w + weight_bytes(fmt, k, n)).next_multiple_of(4);
        at = bias + n * 4;
        *part = QPart { fmt, w, bias, k, n, ycol };
        sixteen &= fmt == BF;
    }
    let norms = at.next_multiple_of(4);
    let (quant, stride) = if sixteen { (None, LAYER) } else { (Some(Quant { parts, norms }), (norms + 4 * D * 4).next_multiple_of(4096)) };
    if stride > LAYER { return Err("the picture reader layout is larger than expected".into()); }
    let (mut ends, mut at) = ([QPart::default(); 3], 0);
    for (end, &(name, k, n)) in ends.iter_mut().zip(&ENDS) {
        let name = format!("{name}.weight");
        let fmt = format(&name, k, n)?;
        if ![BF, Q8_OWN].contains(&fmt) { return Err(format!("{name}: the last three matrices of the picture reader must be all in BF16 or F16, or all in Q8_0")); }
        let bias = at + weight_bytes(fmt, k, n);
        *end = QPart { fmt, w: at, bias, k, n, ycol: 0 };
        at = bias + n * 4;
    }
    Ok(Plan { quant, stride, ends, tail: at + 2 * D * 4 })
}
/// Whether the picture reader can take this file, from its header alone.
pub fn check(g: &Gguf) -> Result<(), String> {
    let int = |k: &str| g.int(&format!("clip.vision.{k}")).unwrap_or(-1) as usize;
    if (int("block_count"), int("embedding_length"), int("feed_forward_length"), int("attention.head_count"), int("patch_size"), int("spatial_merge_size"), int("projection_dim")) != (LAYERS, D, F, HEADS, PATCH, 2, H) || Kind::of(g) != Some(Kind::Muse) {
        return Err("not the picture reader of Muse Glimmer 1.5 30B".into());
    }
    plan(g).map(|_| ())
}

pub struct Eyes { w: *mut u8, locked: bool, first: Vec<f32>, places: Vec<f32>, start: Vec<f32>, eps: f32, k: Kernels, plan: Plan }
unsafe impl Send for Eyes {}
#[derive(Clone, Copy)]
struct Kernels { norm: Kernel, gemm: Kernel, gemm_q: Kernel, gemm_q8: Kernel, split: Kernel, dot: Kernel, soft: Kernel, val: Kernel, sum: Kernel, fold: Kernel, act: Kernel }

impl Eyes {
    /// Hands out the working memory for `gw` x `gh` patches from `at` on; returns it and where it ends.
    fn lay(at: Ptr, gw: usize, gh: usize) -> ([Ptr; 16], Ptr) {
        let n = gw * gh;
        let np = n.next_multiple_of(32);
        let filled = squares(gw, gh, SIDE).2.iter().map(|s| s.np as usize).sum::<usize>().max(np);
        let split = filled * 2 * HEADS * HD * 2;
        let scores = HEADS * (QUERIES * np).max(SQUARE * SQUARE.min(filled)) * 4;
        let mut at = at;
        let sizes = [LAYER, LAYER, n * D * 4, n * H.max(D) * 4, split, split, split, scores, scores, HEADS * SQUARE * 4, HEADS * (QUERIES * np.div_ceil(PART)).max(SQUARE) * 128 * 4, n.min(WIDE) * F * 4, gw.max(gh) * FREQS * 2 * 4, n * 16, n * 16, n * 8];
        let p = sizes.map(|n| { let p = at; at += n.next_multiple_of(4096) as Ptr; p });
        (p, at.max(p[4] + TAIL.next_multiple_of(4096) as Ptr)) // the last matrices take the place of queries, keys, values and what follows
    }
}

impl Reader for Eyes {
    fn load(file: &Path, _: EyesMemory) -> Result<Eyes, String> {
        let g = Gguf::open(file)?;
        check(&g).map_err(|e| format!("{}: {e}", file.display()))?;
        let floats = |n: &str, len: usize| g.floats(n).and_then(|v| if v.len() == len { Ok(v) } else { Err(format!("{n}: unexpected size")) });
        let plan = plan(&g)?;
        let tail_off = LAYERS * plan.stride;
        let size = (tail_off + plan.tail).next_multiple_of(4096);
        let w = mem::big_host(size)?;
        let locked = mem::lock(w, 1, size, 256 << 20) == 1;
        let put = |at: usize, v: &[f32]| unsafe { std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, w.add(at), v.len() * 4) };
        let mut jobs: Vec<(String, QPart)> = vec![]; // what to read, and where in all of it it goes
        if let Some(q) = &plan.quant {
            for l in 0..LAYERS {
                let base = l * plan.stride;
                for (part, (name, ..)) in q.parts.iter().zip(QSLOTS) {
                    jobs.push((format!("v.blk.{l}.{name}.weight"), QPart { w: base + part.w, ..*part }));
                    put(base + part.bias, &floats(&format!("v.blk.{l}.{name}.bias"), part.n)?);
                }
                for (i, name) in ["ln1.weight", "ln1.bias", "ln2.weight", "ln2.bias"].iter().enumerate() { put(base + q.norms + i * D * 4, &floats(&format!("v.blk.{l}.{name}"), D)?); }
            }
        } else {
            for l in 0..LAYERS {
                let mut at = l * LAYER;
                for p in PARTS {
                    let names: &[&str] = if p.0.is_empty() { &["attn_q", "attn_k", "attn_v"] } else { &[p.0] };
                    let each = p.2 / names.len();
                    for (i, n) in names.iter().enumerate() {
                        jobs.push((format!("v.blk.{l}.{n}.weight"), QPart { fmt: BF, w: at + i * p.1 * each * 2, k: p.1, n: each, ..Default::default() }));
                        put(at + p.1 * p.2 * 2 + i * each * 4, &floats(&format!("v.blk.{l}.{n}.bias"), each)?);
                    }
                    at += bytes(p);
                }
                for (i, n) in ["ln1.weight", "ln1.bias", "ln2.weight", "ln2.bias"].iter().enumerate() { put(at + i * D * 4, &floats(&format!("v.blk.{l}.{n}"), D)?); }
            }
        }
        for (end, p) in plan.ends.iter().zip(ENDS) { jobs.push((format!("{}.weight", p.0), QPart { w: tail_off + end.w, ..*end })); put(tail_off + end.bias, &vec![0.0; end.n]); }
        for (i, n) in ["v.post_ln.weight", "v.post_ln.bias"].iter().enumerate() { put(tail_off + plan.tail - (2 - i) * D * 4, &floats(n, D)?); }
        jobs.sort_by_key(|j| g.tensor(&j.0).unwrap().off);
        let (next, err, to) = (AtomicUsize::new(0), Mutex::new(None), w as usize);
        std::thread::scope(|s| for _ in 0..8 {
            s.spawn(|| {
                let mut buf = Aligned::new();
                while let Some((name, p)) = jobs.get(next.fetch_add(1, Relaxed)) {
                    let t = g.tensor(name).unwrap();
                    let to = unsafe { std::slice::from_raw_parts_mut((to + p.w) as *mut u8, weight_bytes(p.fmt, p.k, p.n)) };
                    let got = g.read(t, 0, p.k * p.n, &mut buf).and_then(|d| { match p.fmt { BF => to.copy_from_slice(&crate::picture::as_bf16(d, t.ty, name)?), Q8_OWN => unsafe { unpack_q8(d, p.k, 0, p.n, to.as_mut_ptr()) }, _ => to.copy_from_slice(d) } Ok(()) });
                    if let Err(e) = got { *err.lock().unwrap() = Some(e); break; }
                }
            });
        });
        if let Some(e) = err.into_inner().unwrap() { return Err(e); }
        // The first matrix takes two frames of a film; a picture is the same frame twice. Turned: for each value of a patch its weights.
        let (a, b) = (floats("v.patch_embd.weight", PX * D)?, floats("v.patch_embd.weight.1", PX * D)?);
        let mut first = vec![0f32; PX * D];
        for o in 0..D { for k in 0..PX { first[k * D + o] = a[o * PX + k] + b[o * PX + k]; } }
        let module = Module::load(hip::gpu().muse())?;
        let k = |n: &str| module.get(n);
        let k = Kernels { norm: k("v_norm"), gemm: k("v_mul"), gemm_q: k("v_mul_q"), gemm_q8: k("v_gemm_q8"), split: k("v_split"), dot: k("v_dot"), soft: k("v_soft"), val: k("v_val"), sum: k("v_sum"), fold: k("v_fold"), act: k("v_act") };
        std::mem::forget(module);
        let eps = match g.meta.get("clip.vision.attention.layer_norm_epsilon") { Some(gguf::Value::Float(f)) => *f as f32, _ => 1e-5 };
        Ok(Eyes { w, locked, first, places: floats("v.position_embd.weight", SIDE * SIDE * D)?, start: [floats("v.pre_ln.weight", D)?, floats("v.pre_ln.bias", D)?].concat(), eps, k, plan })
    }

    fn room(p: &Picture) -> usize { Self::lay(0, p.gw * 2, p.gh * 2).1 as usize }

    fn read(&mut self, pic: &Picture, at: Ptr, main: Stream, copy: Stream, ferry: &Ferry) -> Result<(), String> {
        if pic.seen().is_some() { return Ok(()); }
        let px = pic.take_patches();
        let (gw, gh) = (pic.gw * 2, pic.gh * 2);
        let n = gw * gh;
        let k = &self.k;
        let ([wa, wb, x, h, q, kk, v, s, p, z, part, ta, rot, near, far, order], _) = Self::lay(at, gw, gh);
        // the first layer on the CPU, in strips of outputs that stay in its cache; then the learned places and the first norm
        let mut e = vec![0f32; n * D];
        let (first, table, start, eps) = (&self.first, &self.places, &self.start, self.eps);
        each_chunk(&mut e, 64 * D, |c, out| {
            for strip in (0..D).step_by(128) {
                for (i, o) in out.chunks_mut(D).enumerate() {
                    let o = &mut o[strip..strip + 128];
                    for (j, &a) in px[(c * 64 + i) * PX..][..PX].iter().enumerate() { let w = &first[j * D + strip..][..128]; for (o, w) in o.iter_mut().zip(w) { *o += a * w; } }
                }
            }
            for (i, o) in out.chunks_mut(D).enumerate() {
                learned(table, gw, gh, (c * 64 + i) % gw, (c * 64 + i) / gw, o);
                let mean = o.iter().map(|&x| x as f64).sum::<f64>() / D as f64;
                let r = 1.0 / (o.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / D as f64 + eps as f64).sqrt();
                for (j, o) in o.iter_mut().enumerate() { *o = ((*o as f64 - mean) * r) as f32 * start[j] + start[D + j]; }
            }
        });
        // cosine and sine for every place, counted from 1, and frequency
        let side = gw.max(gh);
        let mut r = vec![0f32; side * FREQS * 2];
        for pos in 0..side { for i in 0..FREQS {
            let f = (pos + 1) as f64 * 10000f64.powf(-(i as f64) / FREQS as f64);
            (r[(pos * FREQS + i) * 2], r[(pos * FREQS + i) * 2 + 1]) = (f.cos() as f32, f.sin() as f32);
        } }
        let (squared, one) = (squares(gw, gh, SIDE), squares(gw, gh, side));
        let both = [squared.1.clone(), one.1.clone()].concat();
        main.copy_h2d(x, e.as_ptr() as _, e.len() * 4);
        main.copy_h2d(rot, r.as_ptr() as _, r.len() * 4);
        main.copy_h2d(near, squared.0.as_ptr() as _, n * 16);
        main.copy_h2d(far, one.0.as_ptr() as _, n * 16);
        main.copy_h2d(order, both.as_ptr() as _, n * 8);
        main.zero(v, (kk - q) as usize);
        main.sync();
        let fetch = |to: Ptr, from: usize, n: usize| { let from = unsafe { self.w.add(from) } as *const u8; if self.locked { copy.copy_h2d(to, from, n) } else { ferry.copy_h2d(&copy, to, from, n) } };
        let g = |n: usize, per: usize| n.div_ceil(per) as u32;
        let norm = |w: Ptr, y: Ptr| main.launch(k.norm, (n as u32, 1), 128, &Norm { x, w, y, n: D as i32, eps });
        // part `m` at `w` for t patches: to y, or added to `add`
        let mul = |m: Part, w: Ptr, t: usize, x: Ptr, y: Ptr, add: Ptr| main.launch(k.gemm, (g(t, 128), g(m.2, 128)), 128, &Mul { w, x, add, y, t: t as i32, k: m.1 as i32, n: m.2 as i32, gelu: 0, bias: w + (m.1 * m.2 * 2) as Ptr });
        let act = |x: Ptr, n: usize| main.launch(k.act, (g(n, 1024), 1), 256, &Act { x }); // the last group may run on into the rest of its 4096-byte page, which is free
        let qmul = |p: QPart, w: Ptr, t: usize, x: Ptr, y: Ptr, add: Ptr, ystride: usize| {
            let (size, wm, bias) = ((g(t, 128), g(p.n, 128)), w + p.w as Ptr, w + p.bias as Ptr);
            let (t, k_, n, ystride, ycol) = (t as i32, p.k as i32, p.n as i32, ystride as i32, p.ycol as i32);
            if p.fmt == Q8_OWN { main.launch(k.gemm_q8, size, 256, &MulQ8Beside { m: MulQ8 { w: wm, s: wm + (p.k * p.n) as Ptr, x, add, y, t, k: k_, n, gelu: 0 }, bias, ystride, ycol }) }
            else { main.launch(k.gemm_q, size, 128, &QMul { w: wm, x, add, y, bias, t, k: k_, n, fmt: p.fmt, ystride, ycol }) }
        };
        let qp = self.plan.quant.as_ref().map(|q| (q.parts, q.norms));
        let (ready, done) = ([Event::new(), Event::new()], [Event::new(), Event::new()]);
        for l in 0..LAYERS {
            // one layer's weights travel while the one before computes
            let (i, w) = (l % 2, [wa, wb][l % 2]);
            copy.wait_event(done[i]);
            fetch(w, l * self.plan.stride, self.plan.stride);
            copy.record(ready[i]);
            main.wait_event(ready[i]);
            let (norms_at, old_mat) = if let Some((_, norms)) = &qp {
                (w + *norms as Ptr, None)
            } else {
                let mut at = w;
                let mat: [Ptr; 4] = PARTS.map(|m| { let p = at; at += bytes(m) as Ptr; p });
                (at, Some(mat))
            };
            let (place, order, groups) = if whole_picture(l) { (far, order + (n * 4) as Ptr, &one.2) } else { (near, order, &squared.2) };
            norm(norms_at, h);
            for o in (0..n).step_by(WIDE) {
                let c = WIDE.min(n - o);
                let hx = h + (o * D * 4) as Ptr;
                if let Some((parts, _)) = &qp {
                    for p in &parts[..3] { qmul(*p, w, c, hx, ta, 0, 3 * D); }
                } else {
                    mul(PARTS[0], old_mat.unwrap()[0], c, hx, ta, 0);
                }
                main.launch(k.split, (c as u32, 1), 256, &Split { x: ta, rot, place, q, k: kk, v, t0: o as i32, gw: gw as i32 });
            }
            for s0 in groups {
                let (cnt_all, np, off) = (s0.n as usize, s0.np as usize, (s0.at as usize * 2 * HEADS * HD * 2) as Ptr);
                let most = if np <= SQUARE { SQUARE } else { QUERIES };
                for q0 in (0..cnt_all).step_by(most) {
                    let cnt = most.min(cnt_all - q0);
                    let a = Look { q: q + off, k: kk + off, v: v + off, s, p, z, part, o: 0, n: s0.n, np: s0.np, q0: q0 as i32, cnt: cnt as i32, parts: np.div_ceil(PART) as i32, most: most as i32 };
                    main.launch(k.dot, ((HEADS * most / 128) as u32, g(cnt_all, 128)), 256, &a);
                    main.launch(k.soft, (cnt as u32, HEADS as u32), 256, &a);
                    main.launch(k.val, ((HEADS * most / 128) as u32, a.parts as u32), 256, &a);
                    main.launch(k.sum, (cnt as u32, HEADS as u32), 128, &Sum { part, z, o: h, order: order + ((s0.i as usize + q0) * 4) as Ptr, parts: a.parts, most: a.most });
                }
            }
            if let Some((parts, _)) = &qp {
                qmul(parts[3], w, n, h, 0, x, D);
            } else {
                mul(PARTS[1], old_mat.unwrap()[1], n, h, 0, x);
            }
            norm(norms_at + (2 * D * 4) as Ptr, h);
            for o in (0..n).step_by(WIDE) {
                let (c, off) = (WIDE.min(n - o), (o * D * 4) as Ptr);
                if let Some((parts, _)) = &qp {
                    qmul(parts[4], w, c, h + off, ta, 0, F);
                    act(ta, c * F);
                    qmul(parts[5], w, c, ta, 0, x + off, D);
                } else {
                    mul(PARTS[2], old_mat.unwrap()[2], c, h + off, ta, 0);
                    act(ta, c * F);
                    mul(PARTS[3], old_mat.unwrap()[3], c, ta, 0, x + off);
                }
            }
            main.record(done[i]);
        }
        // four patches become one, then the model's own width
        main.sync();
        copy.sync();
        fetch(q, LAYERS * self.plan.stride, self.plan.tail);
        copy.sync();
        let cells = n / 4;
        let end = |i: usize, x: Ptr, y: Ptr| { let p = self.plan.ends[i]; if p.fmt == BF { mul(ENDS[i], q + p.w as Ptr, cells, x, y, 0) } else { qmul(p, q, cells, x, y, 0, p.n) } };
        norm(q + (self.plan.tail - 2 * D * 4) as Ptr, h);
        main.launch(k.fold, (cells as u32, 1), 128, &Fold { x: h, y: x, gw: gw as i32 });
        end(0, x, h);
        act(h, cells * 4096);
        end(1, h, x);
        act(x, cells * 4096);
        end(2, x, h);
        let mut out = vec![0f32; cells * H];
        main.sync();
        main.copy_d2h(out.as_mut_ptr() as _, h, out.len() * 4);
        main.sync();
        for e in ready.into_iter().chain(done) { e.free(); }
        pic.set_seen(out);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn cut_into_squares() {
        let (place, order, all) = squares(70, 40, 32);
        assert_eq!(all.iter().map(|s| (s.at, s.n, s.np, s.i)).collect::<Vec<_>>(), [(0, 1024, 1024, 0), (1024, 1024, 1024, 1024), (2048, 192, 192, 2048), (2240, 256, 256, 2240), (2496, 256, 256, 2496), (2752, 48, 64, 2752)]);
        assert!(order.iter().enumerate().all(|(i, &t)| { let p = place[t as usize]; let s = all.iter().find(|s| s.at == p.at).unwrap(); (s.i + p.i) as usize == i }));
        assert_eq!(order[1024 + 33], 70 + 33);
        let (_, order, all) = squares(70, 40, 70);
        assert!(all.len() == 1 && order.iter().enumerate().all(|(i, &t)| i == t as usize));
    }
    #[test] fn formats_of_files() {
        let file = |layers: [u32; 6], ends: [u32; 3]| {
            let t = |name: String, ty: u32, k: usize, n: usize| gguf::Tensor { name, ty, dims: vec![k, n], file: 0, off: 0 };
            let mut v: Vec<_> = (0..LAYERS).flat_map(|l| QSLOTS.iter().zip(layers).map(move |(&(name, k, n, _), ty)| t(format!("v.blk.{l}.{name}.weight"), ty, k, n))).collect();
            v.extend(ENDS.iter().zip(ends).map(|(&(name, k, n), ty)| t(format!("{name}.weight"), ty, k, n)));
            Gguf::listed(v)
        };
        use gguf::{BF16, F16, Q4_1, Q4_K, Q8_0};
        // 16 bits: as ever
        for ty in [BF16, F16] {
            let p = plan(&file([ty; 6], [ty; 3])).unwrap();
            assert!(p.quant.is_none() && p.ends.iter().all(|e| e.fmt == BF) && (p.stride, p.tail) == (LAYER, TAIL));
        }
        // the makers' INT4 file: the layers as in the file, the ends in 16 bits
        let p = plan(&file([Q8_0, Q8_0, Q8_0, Q8_0, Q4_1, Q4_1], [BF16; 3])).unwrap();
        assert_eq!((p.quant.unwrap().parts.map(|p| p.fmt), p.ends.map(|e| e.fmt), p.tail), ([Q8, Q8, Q8, Q8, Q4, Q4], [BF; 3], TAIL));
        // everything in Q8_0: nothing of it is rounded, and nothing overlaps
        let p = plan(&file([Q8_0; 6], [Q8_0; 3])).unwrap();
        let q = p.quant.unwrap();
        for (parts, end) in [(&q.parts[..], q.norms), (&p.ends[..], p.tail - 2 * D * 4)] {
            let mut at = 0;
            for p in parts { assert!(p.fmt == Q8_OWN && p.w >= at && p.w % 16 == 0 && p.bias == p.w + p.k * p.n / 32 * 34); at = p.bias + p.n * 4; }
            assert_eq!(at, end);
        }
        assert!(p.stride * 9 < LAYER * 5 && p.tail * 9 < TAIL * 5);
        // said at the start, not at the first picture
        let says = |layers, ends| plan(&file(layers, ends)).err().unwrap();
        assert!(says([Q8_0; 6], [Q8_0, Q4_1, Q8_0]).starts_with("mm.0.weight"));
        assert!(says([Q8_0; 6], [BF16, BF16, Q4_1]).starts_with("mm.2.weight"));
        assert!(says([Q4_K; 6], [BF16; 3]).contains("type 12"));
        let mut odd = file([Q8_0; 6], [Q8_0; 3]);
        odd.tensors.get_mut("v.blk.7.ffn_up.weight").unwrap().ty = Q4_1;
        assert!(plan(&odd).err().unwrap().starts_with("v.blk.7.ffn_up.weight"));
    }
    #[test] fn every_picture_fits() {
        // the longest pictures for every width, in tokens; shorter ones take less
        let most = (1..=4096).map(|w| Eyes::lay(0, 2 * w, 4096 / w * 2).1 as usize).max().unwrap();
        assert!(most <= MOST && MOST - most < 1 << 20, "{most}");
    }
    #[test] fn learned_places() {
        let table: Vec<f32> = (0..SIDE * SIDE * D).map(|i| (i / D) as f32 + 1.0).collect(); // each place holds its own number
        let at = |gw, gh, x, y| { let mut o = vec![0f32; D]; learned(&table, gw, gh, x, y, &mut o); o[7] };
        assert_eq!((at(32, 32, 5, 3), at(16, 32, 0, 1), at(32, 16, 0, 0)), ((3 * 32 + 6) as f32, 33.5, 17.0));
        assert_eq!(at(64, 32, 0, 0), 0.75); // a quarter of it lies beyond the edge
    }
}
