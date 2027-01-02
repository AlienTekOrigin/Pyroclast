// `pyroclast hy4-test`: every Hy4 decode kernel alone, on made-up numbers, against plain.rs. No model needed.
use super::engine::{LookNear as Near, NearWords, NEAR_BYTES, ROWS_PER_TOKEN, SWA_RING, VT, rope_turns, row_ids};
use super::kq;
use super::model::*;
use super::plain;
use super::table::Table;
use crate::gguf::{bf16_to_f32, f16_to_f32, f32_to_f16, Q4_K, Q6_K};
use crate::hip::{self, Module, Ptr, Stream};
use crate::rows::{Place, Rows};
use std::time::Instant;

/// Rows of work on all cores, without a library.
fn each<T: Send, F: Fn(usize) -> T + Sync>(n: usize, f: F) -> Vec<T> {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut all: Vec<(usize, T)> = std::thread::scope(|s| {
        let h: Vec<_> = (0..threads).map(|_| s.spawn(|| { let mut v = vec![]; loop { let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed); if i >= n { return v; } v.push((i, f(i))); } })).collect();
        h.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    all.sort_by_key(|a| a.0);
    all.into_iter().map(|a| a.1).collect()
}

struct Lab { s: Stream, m: Module, seed: u64, fail: bool }
impl Lab {
    fn new() -> Result<Lab, String> {
        Ok(Lab { s: Stream::new(), m: Module::load(hip::gpu().hy4())?, seed: 0x9E37_79B9_7F4A_7C15, fail: false })
    }
    fn next(&mut self) -> u32 { let s = &mut self.seed; *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17; (*s >> 16) as u32 }
    /// About as normal numbers are: most of them small, some large.
    fn num(&mut self) -> f32 { let a = (0..4).map(|_| (self.next() % 20001) as f32 / 10000.0 - 1.0).sum::<f32>(); a * 0.9 }
    fn nums(&mut self, n: usize, by: f32) -> Vec<f32> { (0..n).map(|_| self.num() * by).collect() }
    fn up<T: Copy>(&self, v: &[T]) -> Ptr { let n = std::mem::size_of_val(v); let p = hip::malloc(n.max(256)); self.s.copy_h2d(p, v.as_ptr() as _, n); self.s.sync(); p }
    fn room(&self, n: usize) -> Ptr { let p = hip::malloc(n.max(256)); self.s.zero(p, n.max(256)); self.s.sync(); p }
    fn get<T: Copy + Default>(&self, p: Ptr, n: usize) -> Vec<T> { let mut v = vec![T::default(); n]; self.s.copy_d2h(v.as_mut_ptr() as _, p, std::mem::size_of_val(&v[..])); self.s.sync(); v }
    fn run<A: Copy>(&self, name: &str, groups: (usize, usize), local: u32, a: &A) { self.s.launch(self.m.get(name), (groups.0 as u32, groups.1 as u32), local, a); self.s.sync(); }
    fn told(&mut self, what: &str, good: bool, how: String) { self.fail |= !good; println!("  {what:64} {how}{}", if good { "" } else { "  <-- FAIL" }); }
    fn near(&mut self, what: &str, got: &[f32], want: &[f64], limit: f64) {
        let e = off(got, want);
        self.told(what, e < limit, format!("off by {e:.1e}"));
    }
    fn same_bits(&mut self, what: &str, got: &[f32], want: &[f32]) {
        let good = got.len() == want.len() && got.iter().zip(want).all(|(a, b)| a.to_bits() == b.to_bits());
        let msg = if good { "bit for bit equal" } else { "bits differ" };
        self.told(what, good, format!("{} values, {msg}", got.len()));
    }
}
fn off(got: &[f32], want: &[f64]) -> f64 {
    let (e, b) = got.iter().zip(want).fold((0f64, 0f64), |a, (g, w)| (a.0 + (*g as f64 - w).powi(2), a.1 + w * w));
    if got.len() == want.len() && b > 0.0 { (e / b).sqrt() } else { f64::NAN }
}
fn wide(v: &[f32]) -> Vec<f64> { v.iter().map(|x| *x as f64).collect() }

// ---------------------------------------------------------------- kernel argument layouts (match kernels/hy4.cpp)
#[repr(C)] #[derive(Clone, Copy)] struct RmsArgs { x: Ptr, w: Ptr, y: Ptr, n: i32, rows: i32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct SandwichArgs { x: Ptr, w: Ptr, st: Ptr, post: Ptr, n: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PSandwichArgs { x: Ptr, w: Ptr, st: Ptr, mix: Ptr, n: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct IhcPreArgs { h: Ptr, f: Ptr, scale: Ptr, base: Ptr, cur: Ptr, mix: Ptr, n: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct IhcPostArgs { st: Ptr, cur: Ptr, post: Ptr, n: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct IhcHeadArgs { h: Ptr, f: Ptr, scale: Ptr, base: Ptr, y: Ptr, n: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct EngramNormArgs { rows: Ptr, norm: Ptr, valid: Ptr, y: Ptr, t: i32, row_stride: i32, row_bytes: i32, kind: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct EngramDeltaArgs { st: Ptr, kv: Ptr, gate: Ptr, pre_gamma: Ptr, hc_scale: Ptr, valid: Ptr, t: i32 }
#[repr(C)] #[derive(Clone, Copy, Default)] struct Route { ids: [u32; KX], wts: [f32; KX] }
#[repr(C)] #[derive(Clone, Copy)] struct RouteArgs { logits: Ptr, bias: Ptr, route: Ptr, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Q8Args { w: Ptr, s: Ptr, x: Ptr, y: Ptr, k: i32, rows: i32, scale: f32, bias: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Q8VecArgs { w: Ptr, s: Ptr, x: Ptr, y: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Q8GluArgs { gw: Ptr, gs: Ptr, uw: Ptr, us: Ptr, x: Ptr, mid: Ptr, k: i32, rows: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct EngramKvArgs { w: Ptr, s: Ptr, r: Ptr, bias: Ptr, kv: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Expert1Args { w: Ptr, x: Ptr, mid: Ptr, kind: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Expert2Args { w: Ptr, mid: Ptr, y: Ptr, kind: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Experts1Args { w: [Ptr; KX], x: Ptr, mid: Ptr, kind: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Experts2Args { w: [Ptr; KX], mid: Ptr, y: Ptr, kind: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct ExpertsShared1Args { arena: Ptr, ram: Ptr, route: Ptr, x: Ptr, mid: Ptr, kind: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct ExpertsShared2Args { arena: Ptr, ram: Ptr, route: Ptr, mid: Ptr, y: Ptr, kind: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PExperts1Args { w: Ptr, x: Ptr, mid: Ptr, kind: i32, n: i32, toks: [i32; VT] }
#[repr(C)] #[derive(Clone, Copy)] struct PExperts2Args { w: Ptr, mid: Ptr, y: Ptr, kind: i32, n: i32, dst: [i32; VT] }
#[repr(C)] #[derive(Clone, Copy)] struct PGroupDesc { w: Ptr, off: u32, cnt: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct PGroups1Args { groups: Ptr, toks: Ptr, x: Ptr, mid: Ptr, kind: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PGroups2Args { groups: Ptr, dsts: Ptr, mid: Ptr, y: Ptr, kind: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct DMixArgs { gpu: Ptr, cpu: Ptr, wts: Ptr, y: Ptr, rows: i32, wt_stride: i32, masks: [u32; VT] }
#[repr(C)] #[derive(Clone, Copy)] struct HeadArgs { w: Ptr, x: Ptr, y: Ptr, k: i32, rows: i32, scale: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct HvNormArgs { x: Ptr, w: Ptr, y: Ptr, n: i32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct HvSplitArgs { x: Ptr, q: Ptr, k: Ptr, v: Ptr, n: i32, np: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct HvLookArgs { q: Ptr, k: Ptr, v: Ptr, s: Ptr, p: Ptr, z: Ptr, part: Ptr, o: Ptr, n: i32, np: i32, q0: i32, cnt: i32, parts: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct HvActArgs { x: Ptr, exact: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct HvGatherArgs { x: Ptr, y: Ptr, cells: i32, ow: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct HvAdd2Args { y: Ptr, x: Ptr, n: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct HvMmArgs { w: Ptr, x: Ptr, bias: Ptr, y: Ptr, t: i32, k: i32, n: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct HvPut4Args { x: Ptr, st: Ptr, t: i32 }

const NORM_EPS_: f32 = 1e-5;
const ENGRAM_EPS_: f64 = 1.1920929e-7;
const WIDE: usize = 4 * H;
const LAT: usize = LATENT;
const XM: usize = M;
const E_DIM: usize = ENGRAM_COLS * ENGRAM_ROW;

// ---------------------------------------------------------------- Q8 helpers
fn q8_make(l: &mut Lab, rows: usize, k: usize) -> Vec<u8> {
    let mut v = vec![0u8; rows * k + rows * (k / 16)];
    for x in &mut v[..rows * k] { *x = ((l.next() % 201) as i32 - 100) as i8 as u8; }
    for r in 0..rows {
        for b in 0..k / 32 {
            let sc = f32_to_f16(1e-4 + (l.next() % 100) as f32 * 1e-6);
            let at = rows * k + r * (k / 16) + b * 2;
            v[at..at + 2].copy_from_slice(&sc.to_le_bytes());
        }
    }
    v
}
fn q8_times(slot: &[u8], rows: usize, k: usize, x: &[f64]) -> Vec<f64> {
    let (w, s) = (&slot[..rows * k], &slot[rows * k..]);
    each(rows, |r| {
        let mut acc = 0f64;
        for b in 0..k / 32 {
            let at = r * (k / 16) + b * 2;
            let sc = f16_to_f32(u16::from_le_bytes([s[at], s[at + 1]])) as f64;
            for i in 0..32 { acc += (w[r * k + b * 32 + i] as i8 as f64) * x[b * 32 + i] * sc; }
        }
        acc
    })
}
fn q8_upload(l: &Lab, slot: &[u8], rows: usize, k: usize) -> (Ptr, Ptr) {
    let p = l.up(slot);
    (p, p + (rows * k) as Ptr)
}

// ---------------------------------------------------------------- norm, sandwich, iHC
fn norms_and_ihc(l: &mut Lab) {
    println!("Norms and hyper-connections");
    let w = l.nums(H, 1.0);
    let x: Vec<f32> = (0..3 * H).map(|_| l.num()).collect();
    let (pw, px, py) = (l.up(&w), l.up(&x), l.room(3 * H * 4));
    l.run("d_rms_norm", (3, 1), 256, &RmsArgs { x: px, w: pw, y: py, n: H as i32, rows: 3, eps: NORM_EPS_ });
    let got = l.get::<f32>(py, 3 * H);
    let want: Vec<f64> = (0..3).flat_map(|t| plain::norm(&wide(&x[t * H..(t + 1) * H]), &wide(&w), NORM_EPS)).collect();
    l.near("d_rms_norm", &got, &want, 1e-5);

    let t = 2;
    let xs = l.nums(t * H, 1.0);
    let ww = l.nums(H, 1.0);
    let post = l.nums(4, 1.0);
    let st: Vec<f32> = (0..t * WIDE).map(|_| l.num()).collect();
    let (pxs, pww, ppost) = (l.up(&xs), l.up(&ww), l.up(&post));
    let pst1 = l.room(t * WIDE * 4);
    l.s.copy_h2d(pst1, st.as_ptr() as _, t * WIDE * 4); l.s.sync();
    l.run("d_sandwich", (t, 1), 256, &SandwichArgs { x: pxs, w: pww, st: pst1, post: ppost, n: H as i32, t: t as i32 });
    let got = l.get::<f32>(pst1, t * WIDE);
    let post64: [f64; 4] = std::array::from_fn(|i| post[i] as f64);
    let want: Vec<f64> = (0..t).flat_map(|i| {
        let residual = wide(&st[i * WIDE..(i + 1) * WIDE]);
        let cur = plain::norm(&wide(&xs[i * H..(i + 1) * H]), &wide(&ww), NORM_EPS);
        plain::hc_post(&residual, &cur, &post64)
    }).collect();
    l.near("d_sandwich (post norm + identity hc_post)", &got, &want, 1e-5);

    let pseq_y = l.room(t * H * 4);
    let pseq_st = l.room(t * WIDE * 4);
    l.s.copy_h2d(pseq_st, st.as_ptr() as _, t * WIDE * 4);
    l.s.sync();
    l.run("d_rms_norm", (t, 1), 256, &RmsArgs { x: pxs, w: pww, y: pseq_y, n: H as i32, rows: t as i32, eps: NORM_EPS_ });
    l.run("d_ihc_post", (t, 1), 256, &IhcPostArgs { st: pseq_st, cur: pseq_y, post: ppost, n: H as i32, t: t as i32 });
    let seq = l.get::<f32>(pseq_st, t * WIDE);
    l.same_bits("d_sandwich equals d_rms_norm + d_ihc_post", &got, &seq);

    #[repr(C)] #[derive(Clone, Copy)] struct PIhcPostArgs { st: Ptr, cur: Ptr, mix: Ptr, n: i32, t: i32 }
    let mixv = l.nums(t * 8, 1.0);
    let psmix = l.up(&mixv);
    let ps_y = l.room(t * H * 4);
    let ps_seq = l.room(t * WIDE * 4);
    let ps_out = l.room(t * WIDE * 4);
    l.s.copy_h2d(ps_seq, st.as_ptr() as _, t * WIDE * 4);
    l.s.copy_h2d(ps_out, st.as_ptr() as _, t * WIDE * 4);
    l.s.sync();
    l.run("d_rms_norm", (t, 1), 256, &RmsArgs { x: pxs, w: pww, y: ps_y, n: H as i32, rows: t as i32, eps: NORM_EPS_ });
    l.run("p_ihc_post", (t, 1), 256, &PIhcPostArgs { st: ps_seq, cur: ps_y, mix: psmix, n: H as i32, t: t as i32 });
    l.run("p_sandwich", (t, 1), 256, &PSandwichArgs { x: pxs, w: pww, st: ps_out, mix: psmix, n: H as i32, t: t as i32 });
    let seq = l.get::<f32>(ps_seq, t * WIDE);
    let sand = l.get::<f32>(ps_out, t * WIDE);
    l.same_bits("p_sandwich equals d_rms_norm + p_ihc_post", &sand, &seq);

    let (fnw, base, scale) = (l.nums(8 * WIDE, 0.02), l.nums(8, 1.0), vec![0.9f32, 1.3]);
    let h: Vec<f32> = (0..t * WIDE).map(|_| l.num()).collect();
    let (pf, pb, ps, ph) = (l.up(&fnw), l.up(&base), l.up(&scale), l.up(&h));
    let (pcur, pmix) = (l.room(t * H * 4), l.room(t * 8 * 4));
    l.run("d_ihc_pre", (t, 1), 256, &IhcPreArgs { h: ph, f: pf, scale: ps, base: pb, cur: pcur, mix: pmix, n: H as i32, t: t as i32 });
    let got_cur = l.get::<f32>(pcur, t * H);
    let got_mix = l.get::<f32>(pmix, t * 8);
    let mut want_cur = vec![];
    let mut want_mix = vec![];
    let mut mixes = vec![];
    for i in 0..t {
        let m = plain::hc_pre(&wide(&h[i * WIDE..(i + 1) * WIDE]), &wide(&fnw), &wide(&scale), &wide(&base));
        want_cur.extend_from_slice(&m.cur);
        want_mix.extend(m.pre.iter().chain(&m.post).copied());
        mixes.push(m);
    }
    l.near("d_ihc_pre: cur", &got_cur, &want_cur, 3e-5);
    l.near("d_ihc_pre: mix", &got_mix, &want_mix, 3e-5);

    let cur_post: Vec<f32> = (0..t * H).map(|_| l.num()).collect();
    let post4 = l.nums(4, 1.0);
    let (pcp, pp4) = (l.up(&cur_post), l.up(&post4));
    let pst2 = l.room(t * WIDE * 4);
    l.s.copy_h2d(pst2, h.as_ptr() as _, t * WIDE * 4); l.s.sync();
    l.run("d_ihc_post", (t, 1), 256, &IhcPostArgs { st: pst2, cur: pcp, post: pp4, n: H as i32, t: t as i32 });
    let got = l.get::<f32>(pst2, t * WIDE);
    let post64: [f64; 4] = std::array::from_fn(|i| post4[i] as f64);
    let want: Vec<f64> = (0..t).flat_map(|i| plain::hc_post(&wide(&h[i * WIDE..(i + 1) * WIDE]), &wide(&cur_post[i * H..(i + 1) * H]), &post64)).collect();
    l.near("d_ihc_post", &got, &want, 1e-5);

    let (hfn, hbase, hscale) = (l.nums(4 * WIDE, 0.02), l.nums(4, 1.0), vec![0.7f32]);
    let (phf, phb, phs, phh, phy) = (l.up(&hfn), l.up(&hbase), l.up(&hscale), l.up(&h), l.room(t * H * 4));
    l.run("d_ihc_head", (t, 1), 256, &IhcHeadArgs { h: phh, f: phf, scale: phs, base: phb, y: phy, n: H as i32, t: t as i32 });
    let got = l.get::<f32>(phy, t * H);
    let want: Vec<f64> = (0..t).flat_map(|i| plain::hc_head(&wide(&h[i * WIDE..(i + 1) * WIDE]), &wide(&hfn), &wide(&hscale), &wide(&hbase))).collect();
    l.near("d_ihc_head (4 mixes)", &got, &want, 3e-5);
    let _ = mixes;
    for p in [pw, px, py, pxs, pww, ppost, pst1, pseq_y, pseq_st, psmix, ps_y, ps_seq, ps_out, pf, pb, ps, ph, pcur, pmix, pcp, pp4, pst2, phf, phb, phs, phh, phy] { hip::free(p); }
}

// ---------------------------------------------------------------- Engram
fn e4m3(b: u8) -> f64 {
    let a = b & 127;
    let v = if a < 8 { a as f64 / 512.0 } else { f32::from_bits(((a as u32) << 20) + 0x3C00_0000) as f64 };
    if b & 128 != 0 { -v } else { v }
}
fn engram_delta_ref(x: &[f64], kv: &[f64], gate: &[f64], pre_gamma: &[f64], hc_scale: &[f64], valid: &[f64]) -> Vec<f64> {
    let any = if valid.iter().sum::<f64>() > 0.0 { 1.0 } else { 0.0 };
    let vr = plain::rrms(&kv[4 * H..5 * H], ENGRAM_EPS_);
    let signal: Vec<f64> = (0..H).map(|i| kv[4 * H + i] * vr * pre_gamma[i]).collect();
    let mut gates = [0f64; 4];
    for j in 0..4 {
        let xj = &x[j * H..(j + 1) * H];
        let kj = &kv[j * H..(j + 1) * H];
        let (xr, kr) = (plain::rrms(xj, ENGRAM_EPS_), plain::rrms(kj, ENGRAM_EPS_));
        let d = (0..H).map(|i| (xj[i] * xr) * (kj[i] * kr) * gate[j * H + i]).sum::<f64>() / (H as f64).sqrt();
        let sign = if d < 0.0 { -1.0 } else { 1.0 };
        gates[j] = plain::sigmoid(sign * d.abs().max(1e-6).sqrt());
    }
    let mut out = x.to_vec();
    for j in 0..4 { for i in 0..H { out[j * H + i] = x[j * H + i] + any * signal[i] * (gates[j] + hc_scale[j * H + i]); } }
    out
}

fn engram(l: &mut Lab) {
    println!("Engram");
    const T: usize = 2;
    let norm = l.nums(E_DIM, 1.0);
    let mut rows = vec![0u8; T * E_DIM];
    for (i, b) in rows.iter_mut().enumerate() {
        *b = match i % 96 {
            0 => 0x00, 1 => 0x80, 2 => 0x01, 3 => 0x07, 4 => 0x87, 5 => 0x08, 6 => 0x7E, 7 => 0xFE, 8 => 0x7F, _ => l.next() as u8,
        };
    }
    let mut valid = vec![1f32; T * 16];
    valid[3] = 0.0; valid[15] = 1.0;
    for c in 0..16 { valid[16 + c] = 0.0; }
    let (prows, pnorm, pvalid, py) = (l.up(&rows), l.up(&norm), l.up(&valid), l.room(T * E_DIM * 4));
    l.run("d_engram_norm", (T, 1), 256, &EngramNormArgs { rows: prows, norm: pnorm, valid: pvalid, y: py, t: T as i32, row_stride: E_DIM as i32, row_bytes: ENGRAM_ROW as i32, kind: crate::gguf::F8 as i32 });
    let got = l.get::<f32>(py, T * E_DIM);
    let mut want = vec![0f64; T * E_DIM];
    for t in 0..T {
        for c in 0..16 {
            let v: Vec<f64> = (0..96).map(|i| e4m3(rows[t * E_DIM + c * 96 + i])).collect();
            let r = plain::rrms(&v, ENGRAM_EPS_);
            for i in 0..96 { want[t * E_DIM + c * 96 + i] = v[i] * r * norm[c * 96 + i] as f64 * valid[t * 16 + c] as f64; }
        }
    }
    l.near("d_engram_norm (F8 rows, per-head RMSNorm, valid mask)", &got, &want, 1e-5);

    // IQ4_NL rows: 3 blocks of 32 values, each an f16 scale and 16 bytes of nibbles.
    const IQ4_ROW: usize = 54;
    let row_stride = 16 * IQ4_ROW;
    let mut qrows = vec![0u8; T * row_stride];
    for t in 0..T {
        for c in 0..16 {
            for b in 0..3 {
                let at = t * row_stride + c * IQ4_ROW + b * 18;
                let sc = f32_to_f16(1e-3 + (l.next() % 100) as f32 * 1e-5);
                qrows[at..at + 2].copy_from_slice(&sc.to_le_bytes());
                for j in 0..16 { qrows[at + 2 + j] = (l.next() & 255) as u8; }
            }
        }
    }
    let pqrows = l.up(&qrows);
    let py2 = l.room(T * E_DIM * 4);
    l.run("d_engram_norm", (T, 1), 256, &EngramNormArgs { rows: pqrows, norm: pnorm, valid: pvalid, y: py2, t: T as i32, row_stride: row_stride as i32, row_bytes: IQ4_ROW as i32, kind: crate::gguf::IQ4_NL as i32 });
    let got2 = l.get::<f32>(py2, T * E_DIM);
    let mut want2 = vec![0f64; T * E_DIM];
    for t in 0..T {
        for c in 0..16 {
            let base = t * row_stride + c * IQ4_ROW;
            let mut v = vec![0f64; 96];
            for b in 0..3 {
                let at = base + b * 18;
                let sc = f16_to_f32(u16::from_le_bytes([qrows[at], qrows[at + 1]])) as f64;
                for j in 0..32 {
                    let x = qrows[at + 2 + (j % 16)];
                    let q = if j < 16 { x & 15 } else { x >> 4 };
                    v[b * 32 + j] = sc * kq::STEPS[q as usize] as f64;
                }
            }
            let r = plain::rrms(&v, ENGRAM_EPS_);
            for i in 0..96 { want2[t * E_DIM + c * 96 + i] = v[i] * r * norm[c * 96 + i] as f64 * valid[t * 16 + c] as f64; }
        }
    }
    l.near("d_engram_norm (IQ4_NL rows, per-head RMSNorm, valid mask)", &got2, &want2, 1e-5);
    hip::free(pqrows); hip::free(py2);

    // kv projection: Q8 [5H][1536] plus bias
    let (kv_w, kv_b) = (q8_make(l, 5 * H, E_DIM), l.nums(5 * H, 1.0));
    let r = l.nums(T * E_DIM, 1.0);
    let (pkw, pks) = q8_upload(l, &kv_w, 5 * H, E_DIM);
    let (pr, pkb, pkv) = (l.up(&r), l.up(&kv_b), l.room(T * 5 * H * 4));
    for t in 0..T {
        l.run("d_engram_kv", (5 * H / 8, 1), 256, &EngramKvArgs { w: pkw, s: pks, r: pr + (t * E_DIM * 4) as Ptr, bias: pkb, kv: pkv + (t * 5 * H * 4) as Ptr });
    }
    let got_kv = l.get::<f32>(pkv, T * 5 * H);
    let mut want_kv = vec![];
    for t in 0..T {
        let y = q8_times(&kv_w, 5 * H, E_DIM, &wide(&r[t * E_DIM..(t + 1) * E_DIM]));
        want_kv.extend(y.into_iter().zip(&kv_b).map(|(v, b)| v + *b as f64));
    }
    l.near("d_engram_kv (Q8 projection + bias)", &got_kv, &want_kv, 1e-5);

    // delta: one token with a valid column, one with none
    let st: Vec<f32> = (0..T * WIDE).map(|_| l.num()).collect();
    let gate_w = l.nums(4 * H, 1.0);
    let pre_gamma = l.nums(H, 1.0);
    let hc_scale = l.nums(4 * H, 1.0);
    let kv_f: Vec<f32> = (0..T * 5 * H).map(|_| l.num()).collect();
    let mut dvalid = vec![1f32; T * 16];
    for c in 0..16 { dvalid[16 + c] = 0.0; }
    dvalid[5] = 0.0;
    let (pst, pgw, ppg, phs, pdv, pkvf) = (l.room(T * WIDE * 4), l.up(&gate_w), l.up(&pre_gamma), l.up(&hc_scale), l.up(&dvalid), l.up(&kv_f));
    l.s.copy_h2d(pst, st.as_ptr() as _, T * WIDE * 4); l.s.sync();
    l.run("d_engram_delta", (T, 1), 256, &EngramDeltaArgs { st: pst, kv: pkvf, gate: pgw, pre_gamma: ppg, hc_scale: phs, valid: pdv, t: T as i32 });
    let got_st = l.get::<f32>(pst, T * WIDE);
    let mut want_st = vec![];
    for t in 0..T {
        want_st.extend(engram_delta_ref(&wide(&st[t * WIDE..(t + 1) * WIDE]), &wide(&kv_f[t * 5 * H..(t + 1) * 5 * H]), &wide(&gate_w), &wide(&pre_gamma), &wide(&hc_scale), &wide(&dvalid[t * 16..(t + 1) * 16])));
    }
    l.near("d_engram_delta (keys, value, gates, hc_scale, mask)", &got_st, &want_st, 3e-5);
    // token 1 had no valid column: its streams must be unchanged.
    l.told("d_engram_delta: all-zero valid leaves streams unchanged", got_st[WIDE..] == st[WIDE..], format!("{} values equal", WIDE));
    for p in [prows, pnorm, pvalid, py, pkw, pr, pkb, pkv, pst, pgw, ppg, phs, pdv, pkvf] { hip::free(p); }
}

// ---------------------------------------------------------------- routing and Q8 projections
fn routing(l: &mut Lab) {
    println!("Router");
    const T: usize = 2;
    let logits: Vec<f32> = (0..T * EXPERTS).map(|_| l.num() * 2.0).collect();
    let bias = l.nums(EXPERTS, 0.5);
    let (pl, pb, pr) = (l.up(&logits), l.up(&bias), l.room(T * std::mem::size_of::<Route>()));
    l.run("d_route", (T, 1), 32, &RouteArgs { logits: pl, bias: pb, route: pr, t: T as i32 });
    let got: Vec<Route> = l.get(pr, T);
    let mut ok = true;
    let mut maxe = 0f64;
    for t in 0..T {
        let want = plain::router(&wide(&logits[t * EXPERTS..(t + 1) * EXPERTS]), &wide(&bias), KX);
        for k in 0..KX {
            if got[t].ids[k] as usize != want[k].0 { ok = false; }
            maxe = maxe.max((got[t].wts[k] as f64 - want[k].1).abs());
        }
    }
    l.told("d_route: top-16 ids and weights", ok && maxe < 1e-5, format!("max weight error {maxe:.1e}"));

    // Tiny probabilities: the denominator is clamped at 6.103515625e-5.
    let small = vec![-20f32; EXPERTS];
    let zero_bias = vec![0f32; EXPERTS];
    let (ps, pz) = (l.up(&small), l.up(&zero_bias));
    l.run("d_route", (1, 1), 32, &RouteArgs { logits: ps, bias: pz, route: pr, t: 1 });
    let got_s: Vec<Route> = l.get(pr, 1);
    let want_s = plain::router(&wide(&small), &wide(&zero_bias), KX);
    let (ok_ids, maxe) = want_s.iter().enumerate().fold((true, 0f64), |(o, e), (k, &(id, w))| (o && got_s[0].ids[k] as usize == id, e.max((got_s[0].wts[k] as f64 - w).abs())));
    l.told("d_route: clamped denominator", ok_ids && maxe < 1e-7, format!("max weight error {maxe:.1e}"));
    // Equal logits: deterministic lowest ids.
    let zeros = vec![0f32; EXPERTS];
    let pzeros = l.up(&zeros);
    l.run("d_route", (1, 1), 32, &RouteArgs { logits: pzeros, bias: pz, route: pr, t: 1 });
    let got_z: Vec<Route> = l.get(pr, 1);
    let want_z = plain::router(&wide(&zeros), &wide(&zero_bias), KX);
    let (ok_ids, maxe) = want_z.iter().enumerate().fold((true, 0f64), |(o, e), (k, &(id, w))| (o && got_z[0].ids[k] as usize == id, e.max((got_z[0].wts[k] as f64 - w).abs())));
    l.told("d_route: ties choose the lowest ids", ok_ids && maxe < 1e-6, format!("max weight error {maxe:.1e}"));
    for p in [pl, pb, pr, ps, pz, pzeros] { hip::free(p); }
}

fn q8_glu_check(l: &mut Lab, what: &str, hidden: usize, middle: usize) {
    let (g, u) = (q8_make(l, middle, hidden), q8_make(l, middle, hidden));
    let d = q8_make(l, hidden, middle);
    let x = l.nums(hidden, 1.0);
    let (pgw, pgs) = q8_upload(l, &g, middle, hidden);
    let (puw, pus) = q8_upload(l, &u, middle, hidden);
    let (pdw, pds) = q8_upload(l, &d, hidden, middle);
    let (px, pm, po) = (l.up(&x), l.room(middle * 4), l.room(hidden * 4));
    l.run("d_q8_glu", (middle.div_ceil(8), 1), 256, &Q8GluArgs { gw: pgw, gs: pgs, uw: puw, us: pus, x: px, mid: pm, k: hidden as i32, rows: middle as i32 });
    let got_m = l.get::<f32>(pm, middle);
    let x64 = wide(&x);
    let gv = q8_times(&g, middle, hidden, &x64);
    let uv = q8_times(&u, middle, hidden, &x64);
    let want_m: Vec<f64> = gv.iter().zip(&uv).map(|(&a, &b)| plain::silu(a) * b).collect();
    l.near(&format!("{what}: d_q8_glu (unclamped)"), &got_m, &want_m, 1e-5);
    l.run("d_q8", (hidden.div_ceil(8), 1), 256, &Q8Args { w: pdw, s: pds, x: pm, y: po, k: middle as i32, rows: hidden as i32, scale: 1.0, bias: 0 });
    let got_o = l.get::<f32>(po, hidden);
    let want_o = q8_times(&d, hidden, middle, &want_m);
    l.near(&format!("{what}: d_q8 down projection"), &got_o, &want_o, 2e-5);
    for p in [pgw, puw, pdw, px, pm, po] { hip::free(p); }
}

fn q8_kernels(l: &mut Lab) {
    println!("Q8 projections and experts");
    // routed_down: hidden -> latent; routed_up: latent -> hidden
    let (down, up) = (q8_make(l, LAT, H), q8_make(l, H, LAT));
    let (x1, x2) = (l.nums(H, 1.0), l.nums(LAT, 1.0));
    let (pdw, pds) = q8_upload(l, &down, LAT, H);
    let (puw, pus) = q8_upload(l, &up, H, LAT);
    let (px1, px2, py1, py2) = (l.up(&x1), l.up(&x2), l.room(LAT * 4), l.room(H * 4));
    l.run("d_routed_down", (LAT / 8, 1), 256, &Q8VecArgs { w: pdw, s: pds, x: px1, y: py1 });
    let got = l.get::<f32>(py1, LAT);
    let want = q8_times(&down, LAT, H, &wide(&x1));
    l.near("d_routed_down (hidden -> latent)", &got, &want, 1e-5);
    l.run("d_routed_up", (H / 8, 1), 256, &Q8VecArgs { w: puw, s: pus, x: px2, y: py2 });
    let got = l.get::<f32>(py2, H);
    let want = q8_times(&up, H, LAT, &wide(&x2));
    l.near("d_routed_up (latent -> hidden)", &got, &want, 1e-5);
    for p in [pdw, puw, px1, px2, py1, py2] { hip::free(p); }

    q8_glu_check(l, "shared expert", H, M);
    q8_glu_check(l, "dense block 0", H, DENSE_FFN);

    // The unclamped path, exercised above 10.
    let mut gw = vec![127u8; 32];
    let sc = f32_to_f16(1.0).to_le_bytes();
    gw.extend_from_slice(&sc);
    let (pg, pu) = (l.up(&gw), l.up(&gw));
    let pxx = l.up(&vec![1f32; 32]);
    let pmid = l.room(4);
    l.run("d_q8_glu", (1, 1), 256, &Q8GluArgs { gw: pg, gs: pg + 32, uw: pu, us: pu + 32, x: pxx, mid: pmid, k: 32, rows: 1 });
    let got = l.get::<f32>(pmid, 1)[0] as f64;
    let want = plain::silu(4064.0) * 4064.0;
    l.told("d_q8_glu: values above 10 stay unclamped", (got - want).abs() < want.abs() * 1e-5 && got > 1e6, format!("{got:.1} vs {want:.1}"));
    for p in [pg, pu, pxx, pmid] { hip::free(p); }
}

// ---------------------------------------------------------------- expert K-quant kernels
fn made_q4k(l: &mut Lab) -> kq::Block {
    let mut b = kq::Block { q: [0; 256], sc: [[0; 2]; 8], sup: [0; 4], low: [[0; 2]; 8] };
    for x in &mut b.q { *x = (l.next() % 16) as u8; }
    for c in 0..8 { b.sc[c] = [(l.next() % 64) as u8, (l.next() % 64) as u8]; }
    let d = f32_to_f16(0.0005 + (l.next() % 100) as f32 * 0.00002);
    let low = f32_to_f16(0.0005 + (l.next() % 100) as f32 * 0.00002);
    b.sup[..2].copy_from_slice(&d.to_le_bytes()); b.sup[2..4].copy_from_slice(&low.to_le_bytes());
    b
}
fn made_q6k(l: &mut Lab) -> kq::Block {
    let mut b = kq::Block { q: [0; 256], sc: [[0; 2]; 8], sup: [0; 4], low: [[0; 2]; 8] };
    for x in &mut b.q { *x = (l.next() % 64) as u8; }
    for c in 0..8 { for h in 0..2 { b.sc[c][h] = ((l.next() % 21) as i32 - 10) as i8 as u8; } }
    let d = f32_to_f16(0.0005 + (l.next() % 100) as f32 * 0.00002);
    b.sup[..2].copy_from_slice(&d.to_le_bytes());
    b
}
fn block_values(ty: u32, b: &kq::Block) -> Vec<f64> {
    let half = |i: usize| f16_to_f32(u16::from_le_bytes([b.sup[i], b.sup[i + 1]])) as f64;
    if ty == Q4_K {
        let (d, l) = (half(0), half(2));
        (0..256).map(|i| { let c = i / 32; d * b.sc[c][0] as f64 * b.q[i] as f64 - l * b.sc[c][1] as f64 }).collect()
    } else {
        let d = half(0);
        (0..256).map(|i| d * (b.sc[i / 32][i / 16 % 2] as i8 as f64) * (b.q[i] as f64 - 32.0)).collect()
    }
}
/// One expert of `kind` (2: down Q6_K, 6: down Q4_K; gate and up Q4_K) in the loader's tiled layout, and its three matrices in file row order.
fn make_expert(l: &mut Lab, kind: usize) -> (Vec<u8>, Vec<Vec<f64>>) {
    let mut slot = vec![0u8; kq::used(kind)];
    let mut refs = Vec::with_capacity(3);
    for which in 0..3 {
        let ty = if which < 2 { Q4_K } else if kind == 2 { Q6_K } else { Q4_K };
        let mut vals = Vec::with_capacity(LAT * XM);
        for r in 0..XM {
            for s in 0..LAT / 256 {
                let b = if ty == Q4_K { made_q4k(l) } else { made_q6k(l) };
                vals.extend(block_values(ty, &b));
                let pos = r * LAT + s * 256;
                let to = kq::parts_of(slot.as_mut_ptr(), std::ptr::null_mut(), kind, which == 2);
                unsafe { kq::store(ty, &b, to, kq::pair(which, pos), |j| kq::seat(which, pos + j * 32)) };
            }
        }
        refs.push(vals);
    }
    (slot, refs)
}

fn kkind(kind: usize) -> i32 {
    let bits = |ty: u32| match ty { Q4_K => 4, Q6_K => 6, crate::gguf::Q5_K => 5, crate::gguf::IQ4_XS => 14, _ => panic!("kind {kind}") };
    let (up, down) = kq::KINDS[kind];
    (bits(up) << 8) | bits(down)
}

fn experts(l: &mut Lab) {
    println!("Routed Q4_K/Q6_K experts");
    for kind in [2usize, 6] {
        let (slot, weights) = make_expert(l, kind);
        let x = l.nums(LAT, 4.0);
        let (pw, px, pmid, py) = (l.up(&slot), l.up(&x), l.room(XM * 4), l.room(LAT * 4));
        // mid before clamp, for the clamp-hit count
        let x64 = wide(&x);
        let g = plain::mul(&weights[0], &x64);
        let u = plain::mul(&weights[1], &x64);
        let hits = g.iter().zip(&u).filter(|(a, b)| **a > 10.0 || **b > 10.0 || **b < -10.0).count();
        let wanted_mid: Vec<f64> = g.iter().zip(&u).map(|(&a, &b)| plain::silu(a.min(10.0)) * b.clamp(-10.0, 10.0)).collect();
        let want: Vec<f64> = plain::mul(&weights[2], &wanted_mid);
        l.told(&format!("kind {kind}: clamp boundary exercised"), hits > 0, format!("{hits} of {XM} rows outside the clamps"));
        l.run("d_expert1", (XM / 32, 1), 192, &Expert1Args { w: pw, x: px, mid: pmid, kind: kkind(kind) });
        let got_m = l.get::<f32>(pmid, XM);
        l.near(&format!("d_expert1 (kind {kind}): clamped gate/up"), &got_m, &wanted_mid, 3e-5);
        l.run("d_expert2", (LAT / 64, 1), 192, &Expert2Args { w: pw, mid: pmid, y: py, kind: kkind(kind) });
        let got = l.get::<f32>(py, LAT);
        l.near(&format!("d_expert2 (kind {kind}): down projection"), &got, &want, 4e-5);
        for p in [pw, px, pmid, py] { hip::free(p); }
    }
    experts_batched(l);
}

fn experts_batched(l: &mut Lab) {
    println!("Batched routed-expert kernels");
    for kind in [2usize, 6] {
        let (slot, _) = make_expert(l, kind);
        let (slot2, _) = make_expert(l, kind);
        let x = l.nums(VT * LAT, 4.0);
        let (pw, pw2, px) = (l.up(&slot), l.up(&slot2), l.up(&x));
        let mut wptr = [0 as Ptr; KX];
        wptr[0] = pw;
        wptr[3] = pw;
        wptr[7] = pw2;
        let (pmid, pout) = (l.room(KX * XM * 4), l.room(KX * LAT * 4));
        l.run("d_experts1", (XM / 32, KX), 192, &Experts1Args { w: wptr, x: px, mid: pmid, kind: kkind(kind) });
        let mid = l.get::<f32>(pmid, KX * XM);
        l.run("d_experts2", (LAT / 64, KX), 192, &Experts2Args { w: wptr, mid: pmid, y: pout, kind: kkind(kind) });
        let out = l.get::<f32>(pout, KX * LAT);
        let (psm, pso) = (l.room(XM * 4), l.room(LAT * 4));
        let mut one = [0 as Ptr; KX];
        one[0] = pw;
        l.run("d_experts1", (XM / 32, KX), 192, &Experts1Args { w: one, x: px, mid: psm, kind: kkind(kind) });
        l.run("d_experts2", (LAT / 64, KX), 192, &Experts2Args { w: one, mid: psm, y: pso, kind: kkind(kind) });
        let one_mid = l.get::<f32>(psm, XM);
        let one_out = l.get::<f32>(pso, LAT);
        l.same_bits(&format!("kind {kind}: d_experts1 equals one slot"), &mid[..XM], &one_mid);
        l.same_bits(&format!("kind {kind}: d_experts2 equals one slot"), &out[..LAT], &one_out);
        for (k, slot_ref) in [(0usize, &slot), (3usize, &slot), (7usize, &slot2)] {
            let xv = x[..LAT].to_vec();
            let mut want = vec![0f32; LAT];
            let mut tmp = Vec::new();
            unsafe { super::maths::expert(super::maths::E::new(slot_ref.as_ptr(), kind + 1), &[xv.as_ptr()], &[want.as_mut_ptr()], &mut tmp); }
            l.near(&format!("kind {kind}: d_experts2 rank {k} against CPU maths::expert"), &out[k * LAT..(k + 1) * LAT], &wide(&want), 5e-5);
        }
        let toks = [0usize, 2, 5, 11, 15];
        let dsts = [1usize, 5, 16, 40, 77];
        let (mut tarr, mut darr) = ([0i32; VT], [0i32; VT]);
        for (j, (&t, &d)) in toks.iter().zip(&dsts).enumerate() { tarr[j] = t as i32; darr[j] = d as i32; }
        let (pmid2, py) = (l.room(VT * XM * 4), l.room(VT * KX * LAT * 4));
        l.run("p_experts1", (XM / 32, 1), 192, &PExperts1Args { w: pw, x: px, mid: pmid2, kind: kkind(kind), n: toks.len() as i32, toks: tarr });
        l.run("p_experts2", (LAT / 64, 1), 192, &PExperts2Args { w: pw, mid: pmid2, y: py, kind: kkind(kind), n: toks.len() as i32, dst: darr });
        let poutv = l.get::<f32>(py, VT * KX * LAT);
        for (j, &t) in toks.iter().enumerate() {
            let xv = x[t * LAT..(t + 1) * LAT].to_vec();
            let mut want = vec![0f32; LAT];
            let mut tmp = Vec::new();
            unsafe { super::maths::expert(super::maths::E::new(slot.as_ptr(), kind + 1), &[xv.as_ptr()], &[want.as_mut_ptr()], &mut tmp); }
            let got = &poutv[dsts[j] * LAT..(dsts[j] + 1) * LAT];
            l.near(&format!("kind {kind}: p_experts2 token {t} against CPU maths::expert"), got, &wide(&want), 5e-5);
            let (psm2, pso2) = (l.room(XM * 4), l.room(LAT * 4));
            let pxs = px + (t * LAT * 4) as Ptr;
            l.run("d_experts1", (XM / 32, KX), 192, &Experts1Args { w: one, x: pxs, mid: psm2, kind: kkind(kind) });
            l.run("d_experts2", (LAT / 64, KX), 192, &Experts2Args { w: one, mid: psm2, y: pso2, kind: kkind(kind) });
            let dec = l.get::<f32>(pso2, LAT);
            l.same_bits(&format!("kind {kind}: p_experts2 token {t} equals decode"), got, &dec);
            for p in [psm2, pso2] { hip::free(p); }
        }
        // The grouped prompt kernels must give the same bits as the single-expert prompt kernels.
        let groups = [PGroupDesc { w: pw, off: 0, cnt: 5 }, PGroupDesc { w: pw2, off: 5, cnt: 2 }];
        let gtoks = [0i32, 2, 5, 11, 15, 1, 3];
        let gdsts = [1i32, 5, 16, 40, 77, 100, 200];
        let (pg, pt, pd, pgm, pgy) = (l.up(&groups), l.up(&gtoks), l.up(&gdsts), l.room(7 * XM * 4), l.room(VT * KX * LAT * 4));
        l.run("p_groups1", (XM / 32, 2), 192, &PGroups1Args { groups: pg, toks: pt, x: px, mid: pgm, kind: kkind(kind) });
        l.run("p_groups2", (LAT / 64, 2), 192, &PGroups2Args { groups: pg, dsts: pd, mid: pgm, y: pgy, kind: kkind(kind) });
        let gout = l.get::<f32>(pgy, VT * KX * LAT);
        for (j, &t) in toks.iter().enumerate() { l.same_bits(&format!("kind {kind}: p_groups token {t} equals p_experts"), &gout[dsts[j] * LAT..(dsts[j] + 1) * LAT], &poutv[dsts[j] * LAT..(dsts[j] + 1) * LAT]); }
        // the wmma first kernel stores its rows as f16
        let (pgm3, pgy3) = (l.room(7 * XM * 2), l.room(VT * KX * LAT * 4));
        let gtasks: Vec<i32> = gtoks.iter().map(|&t| t * KX as i32).collect();
        let pat = l.up(&gtasks);
        let px16 = l.up(&x.iter().map(|&v| f32_to_f16(v)).collect::<Vec<u16>>());
        l.run("p_groups_s1_wmma", (XM.div_ceil(128), 2), 256, &PGroups1Args { groups: pg, toks: pat, x: px16, mid: pgm3, kind: kkind(kind) });
        l.run("p_groups_s2_wmma", (LAT.div_ceil(256), 2), 256, &PGroups2Args { groups: pg, dsts: pat, mid: pgm3, y: pgy3, kind: kkind(kind) });
        let gw = l.get::<f32>(pgy3, VT * KX * LAT);
        for (j, &d) in gdsts.iter().enumerate() {
            const S: usize = LAT;
            let want: Vec<f64> = wide(&gout[d as usize * S..(d as usize + 1) * S]);
            let at = (gtasks[j] as usize) * S;
            l.near(&format!("kind {kind}: p_groups wmma token {}", gtoks[j]), &gw[at..at + S], &want, 2e-2);
        }
        for p in [pat, px16, pgm3, pgy3] { hip::free(p); }
        let xv = x[LAT..2 * LAT].to_vec();
        let mut want = vec![0f32; LAT];
        let mut tmp = Vec::new();
        unsafe { super::maths::expert(super::maths::E::new(slot2.as_ptr(), kind + 1), &[xv.as_ptr()], &[want.as_mut_ptr()], &mut tmp); }
        l.near(&format!("kind {kind}: p_groups second expert token 1 against CPU maths::expert"), &gout[100 * LAT..101 * LAT], &wide(&want), 5e-5);
        for p in [pg, pt, pd, pgm, pgy] { hip::free(p); }
        for p in [pw, pw2, px, pmid, pout, psm, pso, pmid2, py] { hip::free(p); }
    }
    let weights: Vec<f32> = (0..KX).map(|_| l.num()).collect();
    let src: Vec<f32> = l.nums(KX * LAT, 1.0);
    let (ps, pwt, py) = (l.up(&src), l.up(&weights), l.room(LAT * 4));
    l.run("d_mix", (LAT.div_ceil(256), 1), 256, &DMixArgs { gpu: ps, cpu: ps, wts: pwt, y: py, rows: 1, wt_stride: 0, masks: [0; VT] });
    let got = l.get::<f32>(py, LAT);
    let want: Vec<f64> = (0..LAT).map(|i| (0..KX).map(|k| weights[k] as f64 * src[k * LAT + i] as f64).sum()).collect();
    l.near("d_mix: weighted sum in fixed order", &got, &want, 1e-5);
    for p in [ps, pwt, py] { hip::free(p); }
}

// ---------------------------------------------------------------- BF16 output head
fn head(l: &mut Lab) {
    println!("Output norm and BF16 head");
    let w = l.nums(H, 1.0);
    let x = l.nums(H, 1.0);
    let (pw, px, py) = (l.up(&w), l.up(&x), l.room(H * 4));
    l.run("d_rms_norm", (1, 1), 256, &RmsArgs { x: px, w: pw, y: py, n: H as i32, rows: 1, eps: NORM_EPS_ });
    let normed = l.get::<f32>(py, H);
    let want_n = plain::norm(&wide(&x), &wide(&w), NORM_EPS);
    l.near("output norm", &normed, &want_n, 1e-5);
    const R: usize = 65;
    let bits: Vec<u16> = (0..R * H).map(|_| ((l.num() * 0.02).to_bits() >> 16) as u16).collect();
    let ph = l.up(&bits);
    let pout = l.room(R * 4);
    l.run("d_head_bf16", (R.div_ceil(32), 1), 256, &HeadArgs { w: ph, x: px, y: pout, k: H as i32, rows: R as i32, scale: 1.0 });
    let got = l.get::<f32>(pout, R);
    let want: Vec<f64> = (0..R).map(|r| (0..H).map(|i| bf16_to_f32(bits[r * H + i]) as f64 * x[i] as f64).sum()).collect();
    l.near("d_head_bf16 (BF16 rows times x)", &got, &want, 1e-5);
    for p in [pw, px, py, ph, pout] { hip::free(p); }
}

// ---------------------------------------------------------------- Engram look-ahead runtime
fn tiny_table() -> Table {
    let vocab = 64usize;
    let words: Vec<u32> = (0..vocab).map(|i| (i as u32 * 7 + 3) as u32).collect();
    let mult: [u64; 12] = std::array::from_fn(|i| 7919 + i as u64 * 104729);
    let sizes: Vec<u64> = (0..64).map(|i| 7 + (i as u64 % 5)).collect();
    let from: Vec<u64> = sizes.iter().scan(0u64, |at, &s| { let o = *at; *at += s; Some(o) }).collect();
    Table::new(words, 123, &mult, &sizes, &from).unwrap()
}
fn runtime() -> Result<(), String> {
    println!("Engram look-ahead fetch");
    let table = tiny_table();
    let row = ENGRAM_ROW;
    let rows = table.rows;
    let path = std::env::temp_dir().join(format!("pyroclast-hy4-near-{}.bin", std::process::id()));
    let mut data = vec![0u8; rows * row];
    for r in 0..rows { for j in 0..row { data[r * row + j] = ((r * 17 + j * 31 + 5) & 255) as u8; } }
    std::fs::write(&path, &data).map_err(|e| format!("{}: {e}", path.display()))?;
    let r = Rows::open(Place { path: path.clone(), off: 0, row, rows }).map_err(|e| { let _ = std::fs::remove_file(&path); e })?;
    let words: Vec<NearWords> = vec![
        [Some(1), Some(2), Some(3)],
        [Some(4), None, Some(2)],
        [Some(999), Some(1), Some(2)],
        [Some(5), Some(6), Some(7)],
    ];
    let near = Near::new(4);
    let mut to = vec![0u8; words.len() * NEAR_BYTES];
    let (batch, valids) = near.fetch_many(&r, &table, &words, to.as_mut_ptr());
    batch.wait();
    let mut ok = valids.len() == words.len();
    let mut checked = 0;
    for (t, w) in words.iter().enumerate() {
        let (ids, valid) = row_ids(&table, *w);
        ok &= valids[t] == valid;
        for k in 0..ROWS_PER_TOKEN {
            let want = &data[ids[k] as usize * row..][..row];
            let got = &to[(t * ROWS_PER_TOKEN + k) * row..][..row];
            ok &= got == want;
            checked += 1;
        }
    }
    println!("  {:<64} {} rows matched{}", "fetch_many: 4 modules x 16 columns per token", checked, if ok { "" } else { "  <-- FAIL" });
    // Look-ahead: two tokens are queued before either is waited for, in distinct ring slots.
    let (b0, v0, p0) = near.fetch(&r, &table, words[0]);
    let (b1, v1, p1) = near.fetch(&r, &table, words[1]);
    b0.wait(); b1.wait();
    let mut ring_ok = p0 != p1;
    for (p, w, v) in [(p0, words[0], v0), (p1, words[1], v1)] {
        let (ids, valid) = row_ids(&table, w);
        ring_ok &= v == valid;
        let buf = unsafe { std::slice::from_raw_parts(p, NEAR_BYTES) };
        for k in 0..ROWS_PER_TOKEN {
            ring_ok &= &buf[k * row..][..row] == &data[ids[k] as usize * row..][..row];
        }
    }
    println!("  {:<64} {}", "fetch: queued look-ahead tokens in ring slots", if ring_ok { "ok" } else { "FAIL  <-- FAIL" });
    drop(near);
    drop(r);
    let _ = std::fs::remove_file(&path);
    if ok && ring_ok { Ok(()) } else { Err("the Engram look-ahead fetch returned wrong rows".into()) }
}

// ---------------------------------------------------------------- Phase 5: MLA, attention and pooled indexer
#[repr(C)] #[derive(Clone, Copy)] struct RopeArgs { x: Ptr, turns: Ptr, pos: Ptr, p0: i32, p1: i32, p2: i32, n: i32, stride: i32, off: i32, mrope: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct P8Args { w: Ptr, s: Ptr, x: Ptr, y: Ptr, bias: Ptr, k: i32, rows: i32, t: i32, scale: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct P8GluArgs { gw: Ptr, gs: Ptr, uw: Ptr, us: Ptr, x: Ptr, mid: Ptr, k: i32, rows: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PAttnSwaArgs { q: Ptr, ring: Ptr, fresh: Ptr, sinks: Ptr, vw: Ptr, vs: Ptr, out: Ptr, work: Ptr, starts: Ptr, pos0: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PAttnSparseArgs { q: Ptr, cache: Ptr, cells: Ptr, sinks: Ptr, vw: Ptr, vs: Ptr, out: Ptr, n_cells: i32, pos0: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PRopeArgs { x: Ptr, turns: Ptr, pos: Ptr, p0: i32, p1: i32, p2: i32, n: i32, stride: i32, off: i32, mrope: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct MlaKvArgs { raw: Ptr, norm: Ptr, out: Ptr, turns: Ptr, pos: Ptr, p0: i32, p1: i32, p2: i32, n: i32, mrope: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct AbsorbArgs { qraw: Ptr, qcur: Ptr, kw: Ptr, ks: Ptr, heads: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct GateArgs { a: Ptr, g: Ptr, n: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct AttnSwaArgs { q: Ptr, ring: Ptr, sinks: Ptr, vw: Ptr, vs: Ptr, out: Ptr, work: Ptr, pos: i32, start: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct AttnSparseArgs { q: Ptr, cache: Ptr, cells: Ptr, sinks: Ptr, vw: Ptr, vs: Ptr, out: Ptr, n_cells: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct IdxStoreArgs { ik: Ptr, vw: Ptr, vs: Ptr, gw: Ptr, gs: Ptr, vf: Ptr, gf: Ptr, out: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct IdxPoolArgs { cache: Ptr, cells: Ptr, ape: Ptr, out: Ptr, n: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PoolNormArgs { x: Ptr, w: Ptr, y: Ptr, n: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct IdxWArgs { w: Ptr, x: Ptr, out: Ptr, scale: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct IdxScoreArgs { q: Ptr, keys: Ptr, w: Ptr, mask: Ptr, out: Ptr, n: i32, pos0: i32, t: i32, stride: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct TopkArgs { scores: Ptr, pools: Ptr, tail: Ptr, out: Ptr, n: i32, pos0: i32, t: i32, stride: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct EmbedArgs { table: Ptr, y: Ptr, row: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct PEmbedArgs { table: Ptr, ids: Ptr, y: Ptr, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct F32RowsArgs { w: Ptr, x: Ptr, y: Ptr, k: i32, rows: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct AddArgs { a: Ptr, b: Ptr, n: i32 }

const IDX_F16: usize = 2 * INDEXER_KEY;
const N_POOL_TEST: usize = 5;

fn f16_vec_bits(v: &[f32]) -> Vec<u16> { v.iter().map(|&x| f32_to_f16(x)).collect() }
fn f16_bits_to_f32(v: &[u16]) -> Vec<f32> { v.iter().map(|&x| f16_to_f32(x)).collect() }
fn tile_place(r: usize, c: usize, kb: usize) -> usize { r / 256 * 256 * kb + c / 2 * 512 + r % 256 * 2 + c % 2 }

fn tiled_q8_make(l: &mut Lab, heads: usize, n: usize, k: usize) -> Vec<u8> {
    let total_w = heads * n * k;
    let mut v = vec![0u8; total_w + heads * (n * k / 16)];
    let kb = k / 32;
    for head in 0..heads {
        let wb = head * n * k;
        let sb = total_w + head * (n * k / 16);
        for r in 0..n {
            for c in 0..kb {
                let q = tile_place(r, c, kb);
                let sc = f32_to_f16(1e-4 + (l.next() % 100) as f32 * 1e-6);
                v[sb + q * 2..sb + q * 2 + 2].copy_from_slice(&sc.to_le_bytes());
                for lane in 0..32 { v[wb + q * 32 + lane] = ((l.next() % 201) as i32 - 100) as i8 as u8; }
            }
        }
    }
    v
}
fn q8_dequant_row_major(slot: &[u8], rows: usize, k: usize) -> Vec<f64> {
    let (w, s) = (&slot[..rows * k], &slot[rows * k..]);
    each(rows, |r| (0..k).map(|c| {
        let b = c / 32;
        let at = r * (k / 16) + b * 2;
        let sc = f16_to_f32(u16::from_le_bytes([s[at], s[at + 1]])) as f64;
        (w[r * k + c] as i8 as f64) * sc
    }).collect::<Vec<f64>>()).into_iter().flatten().collect()
}
fn tiled_q8_dequant(slot: &[u8], heads: usize, n: usize, k: usize) -> Vec<f64> {
    let total_w = heads * n * k;
    let kb = k / 32;
    each(heads * n, |rr| {
        let (head, r) = (rr / n, rr % n);
        let w = &slot[head * n * k..(head + 1) * n * k];
        let s = &slot[total_w + head * (n * k / 16)..total_w + (head + 1) * (n * k / 16)];
        (0..k).map(|c| {
            let q = tile_place(r, c / 32, kb);
            let sc = f16_to_f32(u16::from_le_bytes([s[q * 2], s[q * 2 + 1]])) as f64;
            (w[q * 32 + c % 32] as i8 as f64) * sc
        }).collect::<Vec<f64>>()
    }).into_iter().flatten().collect()
}
fn tiled_q8_times(slot: &[u8], heads: usize, head: usize, n: usize, k: usize, x: &[f64]) -> Vec<f64> {
    let total_w = heads * n * k;
    let kb = k / 32;
    let w = &slot[head * n * k..(head + 1) * n * k];
    let s = &slot[total_w + head * (n * k / 16)..total_w + (head + 1) * (n * k / 16)];
    each(n, |r| {
        let mut acc = 0f64;
        for c in 0..kb {
            let q = tile_place(r, c, kb);
            let sc = f16_to_f32(u16::from_le_bytes([s[q * 2], s[q * 2 + 1]])) as f64;
            for lane in 0..32 { acc += (w[q * 32 + lane] as i8 as f64) * x[c * 32 + lane] * sc; }
        }
        acc
    })
}

fn rope(l: &mut Lab) {
    println!("RoPE");
    let turns = rope_turns(ROPE_BASE);
    let pt = l.up(&turns);
    let x = l.nums(2 * ROT, 1.0);
    let px = l.up(&x);
    l.run("d_rope", (2, 1), 32, &RopeArgs { x: px, turns: pt, pos: 0, p0: 7, p1: 0, p2: 0, n: 2, stride: ROT as i32, off: 0, mrope: 0 });
    let got = l.get::<f32>(px, 2 * ROT);
    let want: Vec<f64> = (0..2).flat_map(|v| { let mut a = wide(&x[v * ROT..(v + 1) * ROT]); plain::rope_norm(&mut a, 7.0, ROPE_BASE); a }).collect();
    l.near("d_rope: text consecutive pairs", &got, &want, 1e-5);
    // M-RoPE with sections [12, 10, 10] over 32 pairs, NeoX output.
    let x2 = l.nums(2 * ROT, 1.0);
    let px2 = l.up(&x2);
    let pos3: Vec<i32> = vec![3, 5, 11, 2, 4, 9];
    let pp = l.up(&pos3);
    l.run("d_rope", (2, 1), 32, &RopeArgs { x: px2, turns: pt, pos: pp, p0: 0, p1: 0, p2: 0, n: 2, stride: ROT as i32, off: 0, mrope: 1 });
    let got2 = l.get::<f32>(px2, 2 * ROT);
    let ps = [[3.0, 5.0, 11.0], [2.0, 4.0, 9.0]];
    let want2: Vec<f64> = (0..2).flat_map(|v| { let mut a = wide(&x2[v * ROT..(v + 1) * ROT]); plain::rope_imrope(&mut a, ps[v], ROPE_BASE); a }).collect();
    l.near("d_rope: M-RoPE sections and NeoX layout", &got2, &want2, 1e-5);
    for p in [pt, px, px2, pp] { hip::free(p); }
}

fn mla_prep(l: &mut Lab) {
    println!("MLA preparation");
    let heads = 2usize;
    let pos = 5usize;
    let cur = l.nums(H, 1.0);
    let qa_norm = l.nums(QR, 1.0);
    let kv_norm = l.nums(KVR, 1.0);
    let qa_slot = q8_make(l, QR, H);
    let qb_slot = q8_make(l, heads * KEY_MLA, QR);
    let kb_slot = tiled_q8_make(l, heads, KVR, NOPE);
    let kv_slot = q8_make(l, KEY_LEN, H);
    let qa_deq = q8_dequant_row_major(&qa_slot, QR, H);
    let qb_deq = q8_dequant_row_major(&qb_slot, heads * KEY_MLA, QR);
    let kb_deq = tiled_q8_dequant(&kb_slot, heads, KVR, NOPE);
    let kv_deq = q8_dequant_row_major(&kv_slot, KEY_LEN, H);
    let pcur = l.up(&cur);
    let pqa_norm = l.up(&qa_norm);
    let pkv_norm = l.up(&kv_norm);
    let pqa = l.up(&qa_slot);
    let pqb = l.up(&qb_slot);
    let pkb = l.up(&kb_slot);
    let pkv = l.up(&kv_slot);
    let turns = rope_turns(ROPE_BASE);
    let pturns = l.up(&turns);
    let qr_raw = l.room(QR * 4);
    let qr = l.room(QR * 4);
    l.run("d_q8", (QR / 8, 1), 256, &Q8Args { w: pqa, s: pqa + (QR * H) as Ptr, x: pcur, y: qr_raw, k: H as i32, rows: QR as i32, scale: 1.0, bias: 0 });
    l.run("d_rms_norm", (1, 1), 256, &RmsArgs { x: qr_raw, w: pqa_norm, y: qr, n: QR as i32, rows: 1, eps: NORM_EPS_ });
    let qraw = l.room(heads * KEY_MLA * 4);
    l.run("d_q8", ((heads * KEY_MLA) / 8, 1), 256, &Q8Args { w: pqb, s: pqb + (heads * KEY_MLA * QR) as Ptr, x: qr, y: qraw, k: QR as i32, rows: (heads * KEY_MLA) as i32, scale: 1.0, bias: 0 });
    l.run("d_rope", (heads, 1), 32, &RopeArgs { x: qraw, turns: pturns, pos: 0, p0: pos as i32, p1: 0, p2: 0, n: heads as i32, stride: KEY_MLA as i32, off: NOPE as i32, mrope: 0 });
    let qcur = l.room(heads * KEY_LEN * 4);
    let kb_total = heads * KVR * NOPE;
    l.run("d_absorb_q", (heads * (KVR / 8), 1), 256, &AbsorbArgs { qraw, qcur, kw: pkb, ks: pkb + kb_total as Ptr, heads: heads as i32 });
    let got_q = l.get::<f32>(qcur, heads * KEY_LEN);
    let want_q = plain::mla_q(&wide(&cur), &qa_deq, &wide(&qa_norm), &qb_deq, &kb_deq, heads, plain::Rope::Text(pos as f64), ROPE_BASE);
    l.near("MLA q: q_a norm, q_b, rope and attn_k_b absorption", &got_q, &want_q, 3e-5);

    // KV path: kv_a_mqa projection is d_q8; norm + rope + f16 cache layout is d_mla_kv.
    let kvraw = l.room(KEY_LEN * 4);
    l.run("d_q8", (KEY_LEN / 8, 1), 256, &Q8Args { w: pkv, s: pkv + (KEY_LEN * H) as Ptr, x: pcur, y: kvraw, k: H as i32, rows: KEY_LEN as i32, scale: 1.0, bias: 0 });
    let kcur = l.room(KEY_LEN * 2);
    l.run("d_mla_kv", (1, 1), 256, &MlaKvArgs { raw: kvraw, norm: pkv_norm, out: kcur, turns: pturns, pos: 0, p0: pos as i32, p1: 0, p2: 0, n: 1, mrope: 0 });
    let got_k_bits = l.get::<u16>(kcur, KEY_LEN);
    let got_k: Vec<f32> = f16_bits_to_f32(&got_k_bits);
    let (k_ref, _v_ref) = plain::mla_kv(&wide(&cur), &kv_deq, &wide(&kv_norm), plain::Rope::Text(pos as f64), ROPE_BASE);
    l.near("d_mla_kv: kv_a norm, k_pe rope and f16 cache row", &got_k, &k_ref, 2e-3);
    // Same with M-RoPE positions.
    let kcur2 = l.room(KEY_LEN * 2);
    let (mp0, mp1, mp2) = (5i32, 7i32, 11i32);
    l.run("d_mla_kv", (1, 1), 256, &MlaKvArgs { raw: kvraw, norm: pkv_norm, out: kcur2, turns: pturns, pos: 0, p0: mp0, p1: mp1, p2: mp2, n: 1, mrope: 1 });
    let got_k2: Vec<f32> = f16_bits_to_f32(&l.get::<u16>(kcur2, KEY_LEN));
    let (k_ref2, _v_ref2) = plain::mla_kv(&wide(&cur), &kv_deq, &wide(&kv_norm), plain::Rope::M([mp0 as f64, mp1 as f64, mp2 as f64]), ROPE_BASE);
    l.near("d_mla_kv: M-RoPE cache row", &got_k2, &k_ref2, 2e-3);
    for p in [pcur, pqa_norm, pkv_norm, pqa, pqb, pkb, pkv, pturns, qr_raw, qr, qraw, qcur, kvraw, kcur, kcur2] { hip::free(p); }
}

fn attn_ref(q: &[f32], heads: usize, keys: &[Vec<f64>], vals: &[Vec<f64>], sinks: &[f32], v_slot: &[u8]) -> Vec<f64> {
    let attn = plain::mla_attend(&wide(q), keys, vals, &wide(sinks), heads, 1.0 / 16.0);
    let mut out = Vec::with_capacity(heads * VAL_MLA);
    for h in 0..heads {
        let ah = &attn[h * KVR..(h + 1) * KVR];
        out.extend(tiled_q8_times(v_slot, heads, h, VAL_MLA, KVR, ah));
    }
    out
}

fn attention(l: &mut Lab) {
    println!("MLA attention");
    // SWA: 64 heads over the temporal window, sinks, then attn_v_b.
    let cache_bits = f16_vec_bits(&l.nums(SWA * KEY_LEN, 1.0));
    let mut ring_bits = vec![0u16; SWA_RING * KEY_LEN];
    ring_bits[..cache_bits.len()].copy_from_slice(&cache_bits);
    let pcache = l.room(SWA_RING * KEY_LEN * 2);
    l.s.copy_h2d(pcache, ring_bits.as_ptr() as _, ring_bits.len() * 2);
    l.s.sync();
    let pwork = l.room(HEADS_SWA * SWA_RING * 4);
    let q = l.nums(HEADS_SWA * KEY_LEN, 1.0);
    let pq = l.up(&q);
    let sinks = l.nums(HEADS_SWA, 0.7);
    let psinks = l.up(&sinks);
    let v_slot = tiled_q8_make(l, HEADS_SWA, VAL_MLA, KVR);
    let v_total = HEADS_SWA * VAL_MLA * KVR;
    let pv = l.up(&v_slot);
    let (pout, pout2) = (l.room(HEADS_SWA * VAL_MLA * 4), l.room(HEADS_SWA * VAL_MLA * 4));
    for pos in [0usize, 510, 511, 512] {
        let n = (pos + 1).min(SWA);
        let start = pos + 1 - n;
        l.run("d_attn_swa", (HEADS_SWA, 1), 1024, &AttnSwaArgs { q: pq, ring: pcache, sinks: psinks, vw: pv, vs: pv + v_total as Ptr, out: pout, work: pwork, pos: pos as i32, start: start as i32 });
        let got = l.get::<f32>(pout, HEADS_SWA * VAL_MLA);
        l.run("d_attn_swa_ref", (HEADS_SWA, 1), 256, &AttnSwaArgs { q: pq, ring: pcache, sinks: psinks, vw: pv, vs: pv + v_total as Ptr, out: pout2, work: pwork, pos: pos as i32, start: start as i32 });
        let old = l.get::<f32>(pout2, HEADS_SWA * VAL_MLA);
        l.near(&format!("d_attn_swa pos {pos} against d_attn_swa_ref"), &got, &old.iter().map(|&x| x as f64).collect::<Vec<_>>(), 2e-6);
        let mut keys = Vec::with_capacity(n);
        let mut vals = Vec::with_capacity(n);
        for i in 0..n {
            let slot = (start + i) % SWA_RING;
            let row = &ring_bits[slot * KEY_LEN..(slot + 1) * KEY_LEN];
            let k64: Vec<f64> = row.iter().map(|&b| f16_to_f32(b) as f64).collect();
            vals.push(k64[..KVR].to_vec());
            keys.push(k64);
        }
        let want = attn_ref(&q, HEADS_SWA, &keys, &vals, &sinks, &v_slot);
        l.near(&format!("d_attn_swa pos {pos} (window {} + sinks + v_b)", n), &got, &want, 5e-5);
    }
    hip::free(pwork);
    // Sparse: 32 heads, selected cells with sentinels.
    let ctx = 8usize;
    let sparse_bits = f16_vec_bits(&l.nums(ctx * KEY_LEN, 1.0));
    let psparse = l.up(&sparse_bits);
    let qs = l.nums(HEADS_SPARSE * KEY_LEN, 1.0);
    let pqs = l.up(&qs);
    let cells_sel = [5u32, 0, 7, 2];
    let mut cells = vec![u32::MAX; TOP_K];
    for (i, &c) in cells_sel.iter().enumerate() { cells[i] = c; }
    let pcells = l.up(&cells);
    let ssinks = l.nums(HEADS_SPARSE, 0.7);
    let pssinks = l.up(&ssinks);
    let sv_slot = tiled_q8_make(l, HEADS_SPARSE, VAL_MLA, KVR);
    let sv_total = HEADS_SPARSE * VAL_MLA * KVR;
    let psv = l.up(&sv_slot);
    let psout = l.room(HEADS_SPARSE * VAL_MLA * 4);
    l.run("d_attn_sparse", (HEADS_SPARSE, 1), 1024, &AttnSparseArgs { q: pqs, cache: psparse, cells: pcells, sinks: pssinks, vw: psv, vs: psv + sv_total as Ptr, out: psout, n_cells: TOP_K as i32 });
    let got_s = l.get::<f32>(psout, HEADS_SPARSE * VAL_MLA);
    // sentinels between the selected cells
    let mut mixed = vec![u32::MAX; TOP_K];
    for (i, &c) in [5u32, 0, 7, 2].iter().enumerate() { mixed[i * 5 + (i % 3)] = c; }
    let pmixed = l.up(&mixed);
    l.run("d_attn_sparse", (HEADS_SPARSE, 1), 1024, &AttnSparseArgs { q: pqs, cache: psparse, cells: pmixed, sinks: pssinks, vw: psv, vs: psv + sv_total as Ptr, out: psout, n_cells: TOP_K as i32 });
    let got_m = l.get::<f32>(psout, HEADS_SPARSE * VAL_MLA);
    let (mut mkeys, mut mvals) = (Vec::new(), Vec::new());
    for &cell in mixed.iter().filter(|&&c| c != u32::MAX) {
        let row = &sparse_bits[cell as usize * KEY_LEN..(cell as usize + 1) * KEY_LEN];
        let k64: Vec<f64> = row.iter().map(|&b| f16_to_f32(b) as f64).collect();
        mvals.push(k64[..KVR].to_vec());
        mkeys.push(k64);
    }
    let want_m = attn_ref(&qs, HEADS_SPARSE, &mkeys, &mvals, &ssinks, &sv_slot);
    l.near("d_attn_sparse with sentinels between the cells", &got_m, &want_m, 5e-5);
    hip::free(pmixed);
    // Kernel time back to back, as `profile` times it with the model: 300 launches, so launch and barrier overhead counts once each.
    fn timed<A: Copy>(l: &Lab, name: &str, grid: (usize, usize), args: &A, bytes: usize) {
        let local = if name == "d_attn_swa_ref" { 256 } else { 1024 };
        l.s.launch(l.m.get(name), (grid.0 as u32, grid.1 as u32), local, args);
        l.s.sync();
        let t0 = std::time::Instant::now();
        for _ in 0..300 { l.s.launch(l.m.get(name), (grid.0 as u32, grid.1 as u32), local, args); }
        l.s.sync();
        let us = t0.elapsed().as_secs_f64() * 1e6 / 300.0;
        println!("  {name:20} {us:7.1} us per launch, {:5.0} GB/s of rows", bytes as f64 / us / 1000.0);
    }
    let swa_args = AttnSwaArgs { q: pq, ring: pcache, sinks: psinks, vw: pv, vs: pv + v_total as Ptr, out: pout, work: pwork, pos: 511, start: 0 };
    let sparse_args = AttnSparseArgs { q: pqs, cache: psparse, cells: pcells, sinks: pssinks, vw: psv, vs: psv + sv_total as Ptr, out: psout, n_cells: TOP_K as i32 };
    for name in ["d_attn_swa", "d_attn_swa_ref"] { timed(l, name, (HEADS_SWA, 1), &swa_args, SWA * KEY_LEN * 2); }
    timed(l, "d_attn_sparse", (HEADS_SPARSE, 1), &sparse_args, TOP_K * KEY_LEN * 2);
    let mut skeys = Vec::new();
    let mut svals = Vec::new();
    for &c in &cells_sel {
        let row = &sparse_bits[c as usize * KEY_LEN..(c as usize + 1) * KEY_LEN];
        let k64: Vec<f64> = row.iter().map(|&b| f16_to_f32(b) as f64).collect();
        svals.push(k64[..KVR].to_vec());
        skeys.push(k64);
    }
    let want_s = attn_ref(&qs, HEADS_SPARSE, &skeys, &svals, &ssinks, &sv_slot);
    l.near("d_attn_sparse: 32 heads, selected cells, sentinels, v_b", &got_s, &want_s, 5e-5);

    // Gate + output projection + post-attention norm (smaller head count keeps the test fast).
    let n_heads = 2usize;
    let dim = n_heads * VAL_MLA;
    let attn = l.nums(dim, 1.0);
    let cur = l.nums(H, 1.0);
    let gate_slot = q8_make(l, dim, H);
    let out_slot = q8_make(l, H, dim);
    let post_norm = l.nums(H, 1.0);
    let pattn = l.up(&attn);
    let pcur = l.up(&cur);
    let pgate = l.up(&gate_slot);
    let poutw = l.up(&out_slot);
    let ppost = l.up(&post_norm);
    let pgate_logits = l.room(dim * 4);
    let poutv = l.room(H * 4);
    let pnormed = l.room(H * 4);
    l.run("d_q8", (dim.div_ceil(8), 1), 256, &Q8Args { w: pgate, s: pgate + (dim * H) as Ptr, x: pcur, y: pgate_logits, k: H as i32, rows: dim as i32, scale: 1.0, bias: 0 });
    l.run("d_gate_mul", (dim.div_ceil(256), 1), 256, &GateArgs { a: pattn, g: pgate_logits, n: dim as i32 });
    l.run("d_q8", (H.div_ceil(8), 1), 256, &Q8Args { w: poutw, s: poutw + (H * dim) as Ptr, x: pattn, y: poutv, k: dim as i32, rows: H as i32, scale: 1.0, bias: 0 });
    l.run("d_rms_norm", (1, 1), 256, &RmsArgs { x: poutv, w: ppost, y: pnormed, n: H as i32, rows: 1, eps: NORM_EPS_ });
    let gate_ref = q8_times(&gate_slot, dim, H, &wide(&cur));
    let gated: Vec<f64> = wide(&attn).iter().zip(&gate_ref).map(|(&a, &g)| a * plain::sigmoid(g)).collect();
    let out_ref = q8_times(&out_slot, H, dim, &gated);
    let want_norm = plain::norm(&out_ref, &wide(&post_norm), NORM_EPS);
    let got_norm = l.get::<f32>(pnormed, H);
    l.near("d_gate_mul + output Q8 + post_attention_norm", &got_norm, &want_norm, 3e-5);
    for p in [pcache, pq, psinks, pv, pout, pout2, psparse, pqs, pcells, pssinks, psv, psout, pattn, pcur, pgate, poutw, ppost, pgate_logits, poutv, pnormed] { hip::free(p); }
}

fn indexer(l: &mut Lab) {
    println!("Pooled indexer");
    // Cache write: indexer.attn_k -> RMSNorm -> comp_value / comp_gate into one f16 row.
    let cur = l.nums(H, 1.0);
    let k_norm = l.nums(INDEXER_KEY, 1.0);
    let ak_slot = q8_make(l, INDEXER_KEY, H);
    let cv_slot = q8_make(l, INDEXER_KEY, INDEXER_KEY);
    let cg_slot = q8_make(l, INDEXER_KEY, INDEXER_KEY);
    let ak_deq = q8_dequant_row_major(&ak_slot, INDEXER_KEY, H);
    let cv_deq = q8_dequant_row_major(&cv_slot, INDEXER_KEY, INDEXER_KEY);
    let cg_deq = q8_dequant_row_major(&cg_slot, INDEXER_KEY, INDEXER_KEY);
    let (val_ref, gate_ref) = plain::indexer_key(&wide(&cur), &ak_deq, &wide(&k_norm), &cv_deq, &cg_deq);
    let pcur = l.up(&cur);
    let pkn = l.up(&k_norm);
    let pak = l.up(&ak_slot);
    let pcv = l.up(&cv_slot);
    let pcg = l.up(&cg_slot);
    let ikraw = l.room(INDEXER_KEY * 4);
    let ik = l.room(INDEXER_KEY * 4);
    let idxrow = l.room(IDX_F16 * 2);
    l.run("d_q8", (INDEXER_KEY / 8, 1), 256, &Q8Args { w: pak, s: pak + (INDEXER_KEY * H) as Ptr, x: pcur, y: ikraw, k: H as i32, rows: INDEXER_KEY as i32, scale: 1.0, bias: 0 });
    l.run("d_rms_norm", (1, 1), 256, &RmsArgs { x: ikraw, w: pkn, y: ik, n: INDEXER_KEY as i32, rows: 1, eps: NORM_EPS_ });
    l.run("d_indexer_store", (IDX_F16.div_ceil(8), 1), 256, &IdxStoreArgs { ik, vw: pcv, vs: pcv + (INDEXER_KEY * INDEXER_KEY) as Ptr, gw: pcg, gs: pcg + (INDEXER_KEY * INDEXER_KEY) as Ptr, vf: 0, gf: 0, out: idxrow });
    let ik_ref = plain::norm(&plain::mul(&ak_deq, &wide(&cur)), &wide(&k_norm), NORM_EPS);
    let got_ik = l.get::<f32>(ik, INDEXER_KEY);
    l.near("indexer attn_k RMSNorm", &got_ik, &ik_ref, 2e-5);
    let got_bits = l.get::<u16>(idxrow, IDX_F16);
    let got_row = f16_bits_to_f32(&got_bits);
    let want_row: Vec<f64> = val_ref.iter().chain(&gate_ref).copied().collect();
    l.near("d_indexer_store: value and gate f16 row", &got_row, &want_row, 2e-3);
    // F32 compressor matrices.
    let cv_f32 = l.nums(INDEXER_KEY * INDEXER_KEY, 0.02);
    let cg_f32 = l.nums(INDEXER_KEY * INDEXER_KEY, 0.02);
    let (pcvf, pcgf) = (l.up(&cv_f32), l.up(&cg_f32));
    let idxrow_f = l.room(IDX_F16 * 2);
    l.run("d_indexer_store", (IDX_F16.div_ceil(8), 1), 256, &IdxStoreArgs { ik, vw: 0, vs: 0, gw: 0, gs: 0, vf: pcvf, gf: pcgf, out: idxrow_f });
    let (val_f, gate_f) = plain::indexer_key(&wide(&cur), &ak_deq, &wide(&k_norm), &wide(&cv_f32), &wide(&cg_f32));
    let got_f = f16_bits_to_f32(&l.get::<u16>(idxrow_f, IDX_F16));
    let want_f: Vec<f64> = val_f.iter().chain(&gate_f).copied().collect();
    l.near("d_indexer_store: F32 compressor f16 row", &got_f, &want_f, 2e-3);
    for p in [pcur, pkn, pak, pcv, pcg, pcvf, pcgf, ikraw, ik, idxrow, idxrow_f] { hip::free(p); }

    // Pool builder, pooled RMSNorm and pooled rope (text and M-RoPE) vs plain::indexer_pool.
    let n_pool = N_POOL_TEST;
    let n_rows = 30usize;
    let cache_vals = l.nums(n_rows * IDX_F16, 1.0);
    let cache_bits = f16_vec_bits(&cache_vals);
    let cells: Vec<u32> = (0..n_pool * KPOOL).map(|i| ((i * 7 + 3) % n_rows) as u32).collect();
    let ape = l.nums(KPOOL * INDEXER_KEY, 1.0);
    let comp_norm = l.nums(INDEXER_KEY, 1.0);
    let pcache = l.up(&cache_bits);
    let pcells = l.up(&cells);
    let pape = l.up(&ape);
    let pcn = l.up(&comp_norm);
    let turns = rope_turns(ROPE_BASE);
    let pturns = l.up(&turns);
    let raw = l.room(n_pool * INDEXER_KEY * 4);
    let norm = l.room(n_pool * INDEXER_KEY * 4);
    let norm2 = l.room(n_pool * INDEXER_KEY * 4);
    l.run("d_indexer_pool", (n_pool.div_ceil(8), 1), 256, &IdxPoolArgs { cache: pcache, cells: pcells, ape: pape, out: raw, n: n_pool as i32 });
    // Reference pooled values from the f16 cache rows.
    let mut values = Vec::new();
    let mut gates = Vec::new();
    let mut first_pos = Vec::new();
    for p in 0..n_pool {
        let mut pv = Vec::with_capacity(KPOOL);
        let mut pg = Vec::with_capacity(KPOOL);
        for m in 0..KPOOL {
            let cell = cells[p * KPOOL + m] as usize;
            let row = &cache_bits[cell * IDX_F16..(cell + 1) * IDX_F16];
            pv.push(row[..INDEXER_KEY].iter().map(|&b| f16_to_f32(b) as f64).collect::<Vec<f64>>());
            pg.push(row[INDEXER_KEY..].iter().map(|&b| f16_to_f32(b) as f64).collect::<Vec<f64>>());
        }
        values.push(pv);
        gates.push(pg);
        first_pos.push(cells[p * KPOOL] as i32);
    }
    l.run("d_pool_norm", (n_pool.div_ceil(8), 1), 256, &PoolNormArgs { x: raw, w: pcn, y: norm, n: n_pool as i32 });
    let pos3: Vec<i32> = (0..n_pool).flat_map(|p| [first_pos[p], 0, 0]).collect();
    let ppos = l.up(&pos3);
    l.run("d_rope", (n_pool, 1), 32, &RopeArgs { x: norm, turns: pturns, pos: ppos, p0: 0, p1: 0, p2: 0, n: n_pool as i32, stride: INDEXER_KEY as i32, off: (INDEXER_KEY - ROT) as i32, mrope: 0 });
    let got_pool = l.get::<f32>(norm, n_pool * INDEXER_KEY);
    let want_pool: Vec<f64> = (0..n_pool).flat_map(|p| plain::indexer_pool(&values[p], &gates[p], &wide(&ape), &wide(&comp_norm), plain::Rope::Text(first_pos[p] as f64), ROPE_BASE)).collect();
    l.near("d_indexer_pool + d_pool_norm + pooled rope (text)", &got_pool, &want_pool, 3e-5);

    // M-RoPE pooled key: positions of the first member are 3D.
    let pos3m: Vec<i32> = (0..n_pool).flat_map(|p| [first_pos[p], (p as i32 * 3 + 4), (p as i32 * 5 + 2)]).collect();
    let pposm = l.up(&pos3m);
    l.run("d_pool_norm", (n_pool.div_ceil(8), 1), 256, &PoolNormArgs { x: raw, w: pcn, y: norm2, n: n_pool as i32 });
    l.run("d_rope", (n_pool, 1), 32, &RopeArgs { x: norm2, turns: pturns, pos: pposm, p0: 0, p1: 0, p2: 0, n: n_pool as i32, stride: INDEXER_KEY as i32, off: (INDEXER_KEY - ROT) as i32, mrope: 1 });
    let got_pool2 = l.get::<f32>(norm2, n_pool * INDEXER_KEY);
    let want_pool2: Vec<f64> = (0..n_pool).flat_map(|p| plain::indexer_pool(&values[p], &gates[p], &wide(&ape), &wide(&comp_norm), plain::Rope::M([first_pos[p] as f64, pos3m[p * 3 + 1] as f64, pos3m[p * 3 + 2] as f64]), ROPE_BASE)).collect();
    l.near("pooled M-RoPE key (sections [12, 10, 10])", &got_pool2, &want_pool2, 3e-5);
    for p in [pcache, pcells, pape, pcn, pturns, raw, norm, norm2, ppos, pposm] { hip::free(p); }

    // Indexer query: attn_q_b * qr, then trailing-64 rope; weights; lightning score with mask.
    let qr = l.nums(QR, 1.0);
    let qb_slot = q8_make(l, INDEXER_HEADS * INDEXER_KEY, QR);
    let pqr = l.up(&qr);
    let pqb = l.up(&qb_slot);
    let piq = l.room(INDEXER_HEADS * INDEXER_KEY * 4);
    l.run("d_q8", (INDEXER_HEADS * INDEXER_KEY / 8, 1), 256, &Q8Args { w: pqb, s: pqb + (INDEXER_HEADS * INDEXER_KEY * QR) as Ptr, x: pqr, y: piq, k: QR as i32, rows: (INDEXER_HEADS * INDEXER_KEY) as i32, scale: 1.0, bias: 0 });
    l.run("d_rope", (INDEXER_HEADS, 1), 32, &RopeArgs { x: piq, turns: pturns, pos: 0, p0: 11, p1: 0, p2: 0, n: INDEXER_HEADS as i32, stride: INDEXER_KEY as i32, off: (INDEXER_KEY - ROT) as i32, mrope: 0 });
    let got_iq = l.get::<f32>(piq, INDEXER_HEADS * INDEXER_KEY);
    let raw_iq = q8_times(&qb_slot, INDEXER_HEADS * INDEXER_KEY, QR, &wide(&qr));
    let mut want_iq = Vec::new();
    for h in 0..INDEXER_HEADS {
        let mut v = raw_iq[h * INDEXER_KEY..(h + 1) * INDEXER_KEY].to_vec();
        plain::indexer_rope(&mut v, plain::Rope::Text(11.0), ROPE_BASE);
        want_iq.extend(v);
    }
    l.near("indexer query: attn_q_b and trailing-64 rope", &got_iq, &want_iq, 2e-5);

    let proj = l.nums(INDEXER_HEADS * H, 1.0);
    let wcur = l.nums(H, 1.0);
    let pproj = l.up(&proj);
    let pwcur = l.up(&wcur);
    let pw = l.room(INDEXER_HEADS * 4);
    let scale = 1.0f32 / ((INDEXER_KEY * INDEXER_HEADS) as f32).sqrt();
    l.run("d_indexer_weights", (1, 1), 256, &IdxWArgs { w: pproj, x: pwcur, out: pw, scale });
    let got_w = l.get::<f32>(pw, INDEXER_HEADS);
    let want_w = plain::indexer_weights(&wide(&wcur), &wide(&proj));
    l.near("d_indexer_weights: projection scaled by 1/sqrt(128*16)", &got_w, &want_w, 1e-5);

    let np = 6usize;
    let q_i = l.nums(INDEXER_HEADS * INDEXER_KEY, 1.0);
    let keys_i = l.nums(np * INDEXER_KEY, 1.0);
    let weights_i = l.nums(INDEXER_HEADS, 0.9);
    let mask_i = vec![0f32, 0.0, f32::NEG_INFINITY, 0.0, 0.0, 0.0];
    let pqi = l.up(&q_i);
    let pki = l.up(&keys_i);
    let pwi = l.up(&weights_i);
    let pmi = l.up(&mask_i);
    let pscore = l.room(np * 4);
    l.run("d_indexer_score", (np.div_ceil(8), 1), 256, &IdxScoreArgs { q: pqi, keys: pki, w: pwi, mask: pmi, out: pscore, n: np as i32, pos0: (np * KPOOL) as i32, t: 1, stride: np as i32 });
    let got_score = l.get::<f32>(pscore, np);
    let keys_vec: Vec<Vec<f64>> = (0..np).map(|p| wide(&keys_i[p * INDEXER_KEY..(p + 1) * INDEXER_KEY])).collect();
    let want_score = plain::indexer_score(&wide(&q_i), &keys_vec, &wide(&weights_i), &wide(&mask_i));
    let got_fin: Vec<f32> = got_score.iter().enumerate().filter(|(i, _)| mask_i[*i].is_finite()).map(|(_, &v)| v).collect();
    let want_fin: Vec<f64> = want_score.iter().enumerate().filter(|(i, _)| mask_i[*i].is_finite()).map(|(_, &v)| v).collect();
    let mut scored_ok = got_score[2].is_infinite() && got_score[2].is_sign_negative() && want_score[2].is_infinite() && want_score[2].is_sign_negative();
    scored_ok &= off(&got_fin, &want_fin) < 2e-5;
    l.told("d_indexer_score: lightning score and mask", scored_ok, format!("off by {:.1e}, masked pool {}", off(&got_fin, &want_fin), got_score[2]));
    let pwide = l.room(np * 4);
    l.run("p_indexer_score", (np.div_ceil(256), 1), 256, &IdxScoreArgs { q: pqi, keys: pki, w: pwi, mask: pmi, out: pwide, n: np as i32, pos0: (np * KPOOL) as i32, t: 1, stride: np as i32 });
    let (wide, one) = (l.get::<f32>(pwide, np), l.get::<f32>(pscore, np));
    let same = wide.iter().zip(&one).all(|(a, b)| a == b || (a - b).abs() <= 2e-5 * (1.0 + b.abs()));
    l.told("p_indexer_score: 32 pools at once against one", same, format!("{np} pools"));
    hip::free(pwide);
    for p in [pqr, pqb, piq, pproj, pwcur, pw, pqi, pki, pwi, pmi, pscore] { hip::free(p); }
}

fn topk_run(l: &Lab, scores: &[f32], pools: &[u32], tail: [u32; 4]) -> Vec<u32> {
    let ps = if scores.is_empty() { 0 } else { l.up(scores) };
    let pp = if pools.is_empty() { 0 } else { l.up(pools) };
    let pt = l.up(&tail);
    let ppout = l.room(TOP_K * 4);
    l.run("d_indexer_topk", (1, 1), 256, &TopkArgs { scores: ps, pools: pp, tail: pt, out: ppout, n: scores.len() as i32, pos0: (scores.len() * KPOOL) as i32, t: 1, stride: scores.len() as i32 });
    let out = l.get::<u32>(ppout, TOP_K);
    for p in [ps, pp, pt, ppout] { if p != 0 { hip::free(p); } }
    out
}
fn eq_slice(a: &[u32], b: &[u32]) -> bool { a == b }

fn selection(l: &mut Lab) {
    println!("Indexer top-k selection");
    let mu = u32::MAX;
    // Short history: one masked pool, one finite pool, duplicated tail cells.
    let out = topk_run(l, &[0.5, f32::NEG_INFINITY, 2.0], &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], [12, 12, 13, 12]);
    let mut ok = eq_slice(&out[0..4], &[0, 1, 2, 3]);
    ok &= eq_slice(&out[4..8], &[mu; 4]);
    ok &= eq_slice(&out[8..12], &[8, 9, 10, 11]);
    ok &= eq_slice(&out[2044..2048], &[12, 13, mu, mu]);
    l.told("d_indexer_topk: short history, masked pool, dedup tail", ok, format!("head {:?} tail {:?}", &out[0..12], &out[2044..2048]));
    // All masked: only the tail remains.
    let out = topk_run(l, &[f32::NEG_INFINITY; 5], &[0u32; 20], [7, 7, 7, 7]);
    let ok = out[0..2044].iter().all(|&x| x == mu) && eq_slice(&out[2044..2048], &[7, mu, mu, mu]);
    l.told("d_indexer_topk: all pools masked keeps only the tail", ok, format!("tail {:?}", &out[2044..2048]));
    // Own complete pool is masked; the tail already carries its cells, so the current token must not be duplicated.
    let out = topk_run(l, &[f32::NEG_INFINITY], &[0, 1, 2, 3], [0, 1, 2, 3]);
    let ok = out[0..2044].iter().all(|&x| x == mu) && eq_slice(&out[2044..2048], &[0, 1, 2, 3]);
    l.told("d_indexer_topk: masked own pool and tail overlap once", ok, format!("tail {:?}", &out[2044..2048]));
    // Radix path with fewer than 511 visible pools and 638 total pools containing many -inf masks.
    let np = 638usize;
    let mut scores = l.nums(300, 2.0);
    scores.extend(std::iter::repeat_n(f32::NEG_INFINITY, np - 300));
    let pools: Vec<u32> = (0..(np * KPOOL) as u32).collect();
    let out = topk_run(l, &scores, &pools, [10000, 10000, 10001, 10000]);
    let mut got_fin: Vec<u32> = out.iter().copied().filter(|&x| x != mu).collect();
    got_fin.sort();
    let mut want_fin: Vec<u32> = (0..(300 * KPOOL) as u32).collect();
    want_fin.push(10000); want_fin.push(10001);
    want_fin.sort();
    let sent = out.iter().filter(|&&x| x == mu).count();
    let ok = got_fin == want_fin && sent == TOP_K - want_fin.len() && eq_slice(&out[2044..2048], &[10000, 10001, mu, mu]);
    l.told("d_indexer_topk: 638 pools, 300 visible, masked rest -> sentinels", ok, format!("{} finite cells, {sent} sentinels, tail {:?}", got_fin.len(), &out[2044..2048]));
    // Ties at the threshold go to the lower pool index.
    let np = 600usize;
    let scores = vec![1.0f32; np];
    let pools: Vec<u32> = (0..(np * KPOOL) as u32).collect();
    let out = topk_run(l, &scores, &pools, [5000, 5000, 5000, 5000]);
    let mut ok = true;
    for p in 0..511 { let base = (p * 4) as u32; ok &= eq_slice(&out[p * 4..p * 4 + 4], &[base, base + 1, base + 2, base + 3]); }
    ok &= eq_slice(&out[2044..2048], &[5000, mu, mu, mu]);
    l.told("d_indexer_topk: equal scores keep lower pool indices", ok, format!("last picked pool {:?} tail {:?}", &out[2040..2044], &out[2044..2048]));
    // Distinct scores: the selected pool indices are the 511 highest, emitted in index order.
    let scores: Vec<f32> = (0..np).map(|i| (((i * 37) % np) as f32) * 0.1).collect();
    let out = topk_run(l, &scores, &pools, [6000, 6000, 6000, 6000]);
    let mut order: Vec<usize> = (0..np).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    order.truncate(511);
    order.sort();
    let mut ok = true;
    for (k, &p) in order.iter().enumerate() {
        let base = (p * 4) as u32;
        ok &= eq_slice(&out[k * 4..k * 4 + 4], &[base, base + 1, base + 2, base + 3]);
    }
    ok &= eq_slice(&out[2044..2048], &[6000, mu, mu, mu]);
    l.told("d_indexer_topk: 600 distinct scores, 511 picks in index order", ok, format!("first picked pools {:?}", &order[..4]));
}

/// Exercises the shared decode expert kernels with the weights in VRAM and in page-locked RAM.
pub fn verify_share() -> Result<String, String> {
    let mut l = Lab::new()?;
    let kind = 2usize;
    let (slot, _) = make_expert(&mut l, kind);
    let n = slot.len().next_multiple_of(4096);
    let host = crate::mem::big_host(n)?;
    unsafe { std::ptr::copy_nonoverlapping(slot.as_ptr(), host, slot.len()); }
    let ram = hip::host_register(host, n).map_err(|e| format!("share test: {e}"))?;
    let arena = l.up(&slot);
    let x = l.nums(LAT, 4.0);
    let px = l.up(&x);
    let (pmid1, pout1, pmid2, pout2) = (l.room(KX * XM * 4), l.room(KX * LAT * 4), l.room(KX * XM * 4), l.room(KX * LAT * 4));
    let off = 4 + KX * 4 + KX * 4;
    let mut route = vec![0u8; 4 + KX * 12];
    for k in 0..KX { route[off + k * 4..off + k * 4 + 4].copy_from_slice(&(-1i32).to_le_bytes()); }
    route[off..off + 4].copy_from_slice(&0i32.to_le_bytes());
    let proute1 = l.up(&route);
    route[off..off + 4].copy_from_slice(&((1i32 << 30) | 0).to_le_bytes());
    let proute2 = l.up(&route);
    let kind = kkind(kind);
    l.run("d_experts_shared1", (XM / 32, KX), 192, &ExpertsShared1Args { arena, ram: 0, route: proute1, x: px, mid: pmid1, kind });
    l.run("d_experts_shared2", (LAT / 64, KX), 192, &ExpertsShared2Args { arena, ram: 0, route: proute1, mid: pmid1, y: pout1, kind });
    l.run("d_experts_shared1", (XM / 32, KX), 192, &ExpertsShared1Args { arena, ram, route: proute2, x: px, mid: pmid2, kind });
    l.run("d_experts_shared2", (LAT / 64, KX), 192, &ExpertsShared2Args { arena, ram, route: proute2, mid: pmid2, y: pout2, kind });
    let a = l.get::<f32>(pout1, LAT);
    let b = l.get::<f32>(pout2, LAT);
    let same = a == b;
    for p in [arena, px, pmid1, pout1, pmid2, pout2, proute1, proute2] { hip::free(p); }
    hip::host_unregister(host);
    if same { Ok("shared experts from RAM and VRAM are bit-identical".into()) } else { Err("shared experts from RAM and VRAM differ".into()) }
}

pub fn verify_indexer() -> Result<String, String> {
    let mut l = Lab::new()?;
    // A compact GPU-vs-plain round of the score and top-k selection kernels.
    let np = 16usize;
    let q = l.nums(INDEXER_HEADS * INDEXER_KEY, 1.0);
    let keys = l.nums(np * INDEXER_KEY, 1.0);
    let w = l.nums(INDEXER_HEADS, 0.9);
    let mask: Vec<f32> = (0..np).map(|i| if i % 5 == 4 { f32::NEG_INFINITY } else { 0.0 }).collect();
    let pq = l.up(&q);
    let pk = l.up(&keys);
    let pw = l.up(&w);
    let pm = l.up(&mask);
    let ps = l.room(np * 4);
    l.run("d_indexer_score", (np.div_ceil(8), 1), 256, &IdxScoreArgs { q: pq, keys: pk, w: pw, mask: pm, out: ps, n: np as i32, pos0: (np * KPOOL) as i32, t: 1, stride: np as i32 });
    let got = l.get::<f32>(ps, np);
    let keys_vec: Vec<Vec<f64>> = (0..np).map(|p| wide(&keys[p * INDEXER_KEY..(p + 1) * INDEXER_KEY])).collect();
    let want = plain::indexer_score(&wide(&q), &keys_vec, &wide(&w), &wide(&mask));
    let got_fin: Vec<f32> = got.iter().enumerate().filter(|(i, _)| mask[*i].is_finite()).map(|(_, &v)| v).collect();
    let want_fin: Vec<f64> = want.iter().enumerate().filter(|(i, _)| mask[*i].is_finite()).map(|(_, &v)| v).collect();
    let e = off(&got_fin, &want_fin);
    let masked_ok = (0..np).all(|i| if mask[i].is_finite() { true } else { got[i].is_infinite() && got[i].is_sign_negative() && want[i].is_infinite() && want[i].is_sign_negative() });
    let pools: Vec<u32> = (0..(np * KPOOL) as u32).collect();
    let cells = topk_run(&l, &got, &pools, [99, 99, 99, 99]);
    let mut ok = e < 2e-5 && masked_ok;
    let mut visible = 0; let mut selected = 0;
    for p in 0..np { if mask[p] > f32::NEG_INFINITY { visible += 1; for k in 0..4 { if cells.contains(&(p as u32 * 4 + k as u32)) { selected += 1; } } } }
    ok &= selected == visible * 4 && cells[2044] == 99 && cells[2045] == u32::MAX;
    for p in [pq, pk, pw, pm, ps] { hip::free(p); }
    if ok { Ok(format!("Hy4 pooled indexer: score off {e:.1e}, {selected} cells selected from {visible} pools, mask and tail agree")) }
    else { Err(format!("Hy4 pooled indexer mismatch: score off {e:.1e}, selected {selected} of {visible}, tail {:?}, masked_ok {masked_ok}", &cells[2044..2048])) }
}

fn engine_helpers(l: &mut Lab) {
    println!("Embedding, F32 rows and add helpers");
    // Q8_0 token table row decode into all four streams.
    let rows = 2usize;
    let mut table = vec![0u8; rows * (H / 32) * 34];
    for r in 0..rows {
        for b in 0..H / 32 {
            let at = (r * (H / 32) + b) * 34;
            let sc = f32_to_f16(0.01 + (l.next() % 100) as f32 * 0.0001);
            table[at..at + 2].copy_from_slice(&sc.to_le_bytes());
            for j in 0..32 { table[at + 2 + j] = (l.next() % 256) as u8; }
        }
    }
    let pt = l.up(&table);
    let py = l.room(4 * H * 4);
    l.run("d_embed", (1, 1), 128, &EmbedArgs { table: pt, y: py, row: 1 });
    let got = l.get::<f32>(py, 4 * H);
    let mut one = vec![0f64; H];
    for b in 0..H / 32 {
        let at = ((H / 32) + b) * 34;
        let sc = f16_to_f32(u16::from_le_bytes([table[at], table[at + 1]])) as f64;
        for j in 0..32 { one[b * 32 + j] = (table[at + 2 + j] as i8 as f64) * sc; }
    }
    let want: Vec<f64> = (0..4).flat_map(|_| one.iter().copied()).collect();
    l.near("d_embed: Q8 row in all four streams", &got, &want, 1e-7);
    // F32 rows.
    let k = 64usize;
    let nr = 16usize;
    let w = l.nums(nr * k, 1.0);
    let x = l.nums(k, 1.0);
    let pw = l.up(&w);
    let px = l.up(&x);
    let prow = l.room(nr * 4);
    l.run("d_f32_rows", (nr / 8, 1), 256, &F32RowsArgs { w: pw, x: px, y: prow, k: k as i32, rows: nr as i32 });
    let got = l.get::<f32>(prow, nr);
    let want: Vec<f64> = (0..nr).map(|r| (0..k).map(|i| w[r * k + i] as f64 * x[i] as f64).sum()).collect();
    l.near("d_f32_rows: router projection", &got, &want, 1e-6);
    // Add.
    let a = l.nums(300, 1.0);
    let b = l.nums(300, 1.0);
    let pa = l.up(&a);
    let pb = l.up(&b);
    l.run("d_add", (300usize.div_ceil(256), 1), 256, &AddArgs { a: pa, b: pb, n: 300 });
    let got = l.get::<f32>(pa, 300);
    let want: Vec<f64> = a.iter().zip(&b).map(|(x, y)| (*x + *y) as f64).collect();
    l.near("d_add", &got, &want, 1e-7);
    for p in [pt, py, pw, px, prow, pa, pb] { hip::free(p); }
}

fn vision(l: &mut Lab) {
    println!("Hy4 picture reader kernels");
    const D: usize = 1152;
    const VHEADS: usize = 16;
    const HD: usize = 72;
    const VK: usize = 128;
    const VSPLIT: usize = VHEADS * VK;
    const VH: usize = 3072;
    // LayerNorm with weight then bias.
    let rows = 3usize;
    let x: Vec<f32> = (0..rows * D).map(|_| l.num()).collect();
    let w: Vec<f32> = (0..2 * D).map(|i| l.num() + if i < D { 1.0 } else { 0.5 }).collect();
    let (px, pw, py) = (l.up(&x), l.up(&w), l.room(rows * D * 4));
    l.run("hv_norm", (rows, 1), 128, &HvNormArgs { x: px, w: pw, y: py, n: D as i32, eps: 1e-5 });
    let got = l.get::<f32>(py, rows * D);
    let mut want = vec![0f64; rows * D];
    for r in 0..rows {
        let row = &x[r * D..(r + 1) * D];
        let mean = row.iter().map(|&v| v as f64).sum::<f64>() / D as f64;
        let var = row.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / D as f64;
        let rr = 1.0 / (var + 1e-5f64).sqrt();
        for i in 0..D { want[r * D + i] = (row[i] as f64 - mean) * rr * w[i] as f64 + w[D + i] as f64; }
    }
    l.near("hv_norm", &got, &want, 2e-5);
    for p in [px, pw, py] { hip::free(p); }

    // Q/K/V split with f16 base and residual planes, 72 real head values in 128 slots.
    let n = 3usize;
    let np = n.next_multiple_of(32);
    let xs: Vec<f32> = (0..n * 3 * D).map(|_| l.num()).collect();
    let (pxs, qb, kb, vb) = (l.up(&xs), l.room(np * VSPLIT * 4), l.room(np * VSPLIT * 4), l.room(np * VSPLIT * 4));
    l.run("hv_split", (n, 1), 256, &HvSplitArgs { x: pxs, q: qb, k: kb, v: vb, n: n as i32, np: np as i32 });
    let qg = l.get::<u16>(qb, np * VSPLIT * 2);
    let kg = l.get::<u16>(kb, np * VSPLIT * 2);
    let vg = l.get::<u16>(vb, np * VSPLIT * 2);
    let mut err = 0f64;
    let mut norm = 0f64;
    let mut zero_bad = 0usize;
    let mut pair = |got: &[u16], at: usize, residual: usize, value: f32, valid: bool| {
        if !valid {
            if got[at] != 0 || got[at + residual] != 0 { zero_bad += 1; }
            return;
        }
        let gotv = f16_to_f32(got[at]) as f64 + f16_to_f32(got[at + residual]) as f64;
        err += (gotv - value as f64).powi(2);
        norm += (value as f64).powi(2);
    };
    let left = n * VSPLIT;
    for t in 0..n {
        for h in 0..VHEADS {
            for i in 0..VK {
                let real = i < HD;
                let c = h * HD + i;
                let qv = if real { xs[t * 3 * D + c] * (4.0f32 / 3.0f32) } else { 0.0 };
                let kv = if real { xs[t * 3 * D + D + c] } else { 0.0 };
                let vv = if real { xs[t * 3 * D + 2 * D + c] } else { 0.0 };
                let at = (h * n + t) * 128 + i;
                pair(&qg, at, left, qv, real);
                pair(&kg, at, left, kv, real);
                let vat = (h * 128 + i) * np + t;
                pair(&vg, vat, np * VSPLIT, vv, real);
            }
        }
    }
    let rel = (err / norm).sqrt();
    l.told("hv_split", rel < 1e-5 && zero_bad == 0, format!("q/k/v f16 base+residual rel off {rel:.1e}, zero padding{}", if zero_bad == 0 { " exact" } else { " WRONG" }));
    for p in [pxs, qb, kb, vb] { hip::free(p); }

    // Sum partial attention outputs for one query batch and scale by z.
    let (cnt, q0, parts, ntok) = (2usize, 2usize, 2usize, 4usize);
    let mut part = vec![0f32; VHEADS * 256 * parts * 128];
    let mut z = vec![0f32; VHEADS * 256];
    for h in 0..VHEADS {
        for t in 0..cnt {
            z[h * 256 + t] = l.num() * 0.3 + 0.5;
            for i in 0..parts {
                for ll in 0..128 { part[((h * 256 + t) * parts + i) * 128 + ll] = l.num(); }
            }
        }
    }
    let (ppart, pz, po) = (l.up(&part), l.up(&z), l.room(ntok * D * 4));
    l.run("hv_sum", (cnt, VHEADS), 128, &HvLookArgs { q: 0, k: 0, v: 0, s: 0, p: 0, z: pz, part: ppart, o: po, n: 0, np: 0, q0: q0 as i32, cnt: cnt as i32, parts: parts as i32 });
    let got = l.get::<f32>(po, ntok * D);
    let mut want = vec![0f64; ntok * D];
    for h in 0..VHEADS {
        for t in 0..cnt {
            let zz = z[h * 256 + t] as f64;
            for ll in 0..HD {
                let mut sum = 0.0;
                for i in 0..parts { sum += part[((h * 256 + t) * parts + i) * 128 + ll] as f64; }
                want[(q0 + t) * D + h * HD + ll] = sum * zz;
            }
        }
    }
    l.near("hv_sum", &got, &want, 1e-6);
    for p in [ppart, pz, po] { hip::free(p); }

    // tanh GELU (ViT) and erf GELU (projector).
    let count = 2048usize;
    let xa: Vec<f32> = (0..count).map(|_| l.num() * 2.0).collect();
    let (pt, pe) = (l.up(&xa), l.up(&xa));
    l.run("hv_act", (count.div_ceil(1024), 1), 256, &HvActArgs { x: pt, exact: 0 });
    l.run("hv_act", (count.div_ceil(1024), 1), 256, &HvActArgs { x: pe, exact: 1 });
    let gt = l.get::<f32>(pt, count);
    let ge = l.get::<f32>(pe, count);
    let erf = |x: f64| -> f64 {
        let t = 1.0 / (1.0 + 0.3275911 * x.abs());
        let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t) * (-x * x).exp();
        if x >= 0.0 { y } else { -y }
    };
    let (mut wt, mut we) = (vec![0f64; count], vec![0f64; count]);
    for i in 0..count {
        let v = xa[i] as f64;
        wt[i] = 0.5 * v * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (v + 0.044715 * v * v * v)).tanh());
        we[i] = 0.5 * v * (1.0 + erf(v / std::f64::consts::SQRT_2));
    }
    l.near("hv_act: tanh GELU", &gt, &wt, 1e-5);
    l.near("hv_act: erf GELU", &ge, &we, 2e-5);
    for p in [pt, pe] { hip::free(p); }

    // 2x2 merge gather with k = kw + 2*kh + 4*channel.
    let (pw_, ph_) = (6usize, 4usize);
    let (ow, oh) = (pw_ / 2, ph_ / 2);
    let cells = ow * oh;
    let xg: Vec<f32> = (0..ph_ * pw_ * D).map(|_| l.num()).collect();
    let (pxg, pyg) = (l.up(&xg), l.room(cells * 4 * D * 4));
    l.run("hv_gather", (cells, 1), 256, &HvGatherArgs { x: pxg, y: pyg, cells: cells as i32, ow: ow as i32 });
    let got = l.get::<f32>(pyg, cells * 4 * D);
    let mut want = vec![0f32; cells * 4 * D];
    for cell in 0..cells {
        let (oy, ox) = (cell / ow, cell % ow);
        for c in 0..D {
            for r in 0..4 {
                let (px0, py0) = (ox * 2 + (r & 1), oy * 2 + (r >> 1));
                want[cell * 4 * D + 4 * c + r] = xg[(py0 * pw_ + px0) * D + c];
            }
        }
    }
    l.told("hv_gather", got == want, "2x2 merge order".into());
    for p in [pxg, pyg] { hip::free(p); }

    let nadd = 1000usize;
    let (aa, bb): (Vec<f32>, Vec<f32>) = ((0..nadd).map(|_| l.num()).collect(), (0..nadd).map(|_| l.num()).collect());
    let (padd, pb) = (l.up(&aa), l.up(&bb));
    l.run("hv_add2", (nadd.div_ceil(256), 1), 256, &HvAdd2Args { y: padd, x: pb, n: nadd as i32 });
    let got = l.get::<f32>(padd, nadd);
    let want: Vec<f64> = aa.iter().zip(&bb).map(|(a, b)| (*a + *b) as f64).collect();
    l.near("hv_add2", &got, &want, 1e-7);
    for p in [padd, pb] { hip::free(p); }

    for &(t, k, nn, with_bias) in &[(5usize, 19usize, 17usize, true), (17, 33, 18, false)] {
        let xm: Vec<f32> = (0..t * k).map(|_| l.num()).collect();
        let wm: Vec<f32> = (0..nn * k).map(|_| l.num()).collect();
        let bm: Vec<f32> = if with_bias { (0..nn).map(|_| l.num()).collect() } else { vec![] };
        let (pxm, pwm) = (l.up(&xm), l.up(&wm));
        let pbm = if with_bias { l.up(&bm) } else { 0 };
        let pym = l.room(t * nn * 4);
        l.run("hv_mm_f32", (t.div_ceil(16), nn.div_ceil(16)), 256, &HvMmArgs { w: pwm, x: pxm, bias: pbm, y: pym, t: t as i32, k: k as i32, n: nn as i32 });
        let got = l.get::<f32>(pym, t * nn);
        let mut want = vec![0f64; t * nn];
        for ti in 0..t { for ni in 0..nn {
            let mut acc = 0.0;
            for ki in 0..k { acc += xm[ti * k + ki] as f64 * wm[ni * k + ki] as f64; }
            want[ti * nn + ni] = acc + if with_bias { bm[ni] as f64 } else { 0.0 };
        } }
        l.near(if with_bias { "hv_mm_f32: bias" } else { "hv_mm_f32: no bias" }, &got, &want, 2e-5);
        for p in [pxm, pwm, pym] { hip::free(p); }
        if with_bias { hip::free(pbm); }
    }

    // Picture embeddings replace token embeddings in all four streams.
    let tp = 2usize;
    let xp: Vec<f32> = (0..tp * VH).map(|_| l.num()).collect();
    let st0: Vec<f32> = (0..tp * 4 * VH).map(|_| l.num()).collect();
    let (pxp, pst) = (l.up(&xp), l.up(&st0));
    l.run("d_put4", (tp, 1), 256, &HvPut4Args { x: pxp, st: pst, t: tp as i32 });
    let got = l.get::<f32>(pst, tp * 4 * VH);
    let mut want = st0.clone();
    for t in 0..tp { for s in 0..4 { for i in 0..VH { want[t * 4 * VH + s * VH + i] = xp[t * VH + i]; } } }
    l.told("d_put4", got == want, "all four streams".into());
    for p in [pxp, pst] { hip::free(p); }
}

fn prompt_parity(l: &mut Lab) {
    println!("Prompt chunk kernels");
    #[repr(C)] #[derive(Clone, Copy)] struct PF32Args { w: Ptr, x: Ptr, y: Ptr, k: i32, rows: i32, t: i32 }
    #[repr(C)] #[derive(Clone, Copy)] struct PIhcPostArgs { st: Ptr, cur: Ptr, mix: Ptr, n: i32, t: i32 }
    #[repr(C)] #[derive(Clone, Copy)] struct PHeadArgs { w: Ptr, x: Ptr, y: Ptr, k: i32, rows: i32, t: i32, scale: f32, stride: i32 }
    #[repr(C)] #[derive(Clone, Copy)] struct PKvStoreArgs { src: Ptr, dst: Ptr, pos0: i32, n: i32, slots: i32 }
    let mut ok = true;
    let (rows, k) = (16usize, 128usize);
    let s1 = q8_make(l, rows, k);
    let s2 = q8_make(l, rows, k);
    let (pw1, ps1) = q8_upload(l, &s1, rows, k);
    let (pw2, ps2) = q8_upload(l, &s2, rows, k);
    let tokens = 33usize;
    let x: Vec<f32> = (0..tokens * k).map(|_| l.num()).collect();
    let px = l.up(&x);
    let pd = l.room(rows * 4);
    let pp = l.room(tokens * rows * 4);
    for t in [1usize, 2, 5, 16, 32, 33] {
        let mut want = vec![];
        for i in 0..t {
            l.run("d_q8", (rows / 8, 1), 256, &Q8Args { w: pw1, s: ps1, x: px + (i * k * 4) as Ptr, y: pd, k: k as i32, rows: rows as i32, scale: 1.25, bias: 0 });
            want.extend(l.get::<f32>(pd, rows));
        }
        l.run("p_q8", (rows.div_ceil(32), t.div_ceil(8)), 256, &P8Args { w: pw1, s: ps1, x: px, y: pp, bias: 0, k: k as i32, rows: rows as i32, t: t as i32, scale: 1.25 });
        ok &= l.get::<f32>(pp, t * rows) == want;
    }
    // Matrix-unit Q8 projection: f16 operands, f32 sums, bounds and bias.
    let (wr, wk, wt) = (130usize, 256usize, 131usize);
    let sw = q8_make(l, wr, wk);
    let (pww, psw) = q8_upload(l, &sw, wr, wk);
    let xw: Vec<f32> = (0..wt * wk).map(|_| l.num()).collect();
    let pw = l.up(&xw);
    let pyw = l.room(wt * wr * 4);
    let bias: Vec<f32> = (0..wr).map(|_| l.num() * 0.1).collect();
    let pb = l.up(&bias);
    l.run("p_q8_wmma", (wt.div_ceil(128), wr.div_ceil(256)), 256, &P8Args { w: pww, s: psw, x: pw, y: pyw, bias: pb, k: wk as i32, rows: wr as i32, t: wt as i32, scale: 1.25 });
    let gotw = l.get::<f32>(pyw, wt * wr);
    let mut wantw = vec![0f64; wt * wr];
    for t in 0..wt {
        let row = q8_times(&sw, wr, wk, &wide(&xw[t * wk..(t + 1) * wk]));
        for r in 0..wr { wantw[t * wr + r] = row[r] * 1.25 + bias[r] as f64; }
    }
    l.near("p_q8_wmma: f16 operands, f32 sums, bounds and bias", &gotw, &wantw, 5e-3);
    for p in [pww, pw, pyw, pb] { hip::free(p); }
    let gd = l.room(rows * 4);
    let gp = l.room(VT * rows * 4);
    for t in [1usize, 2, 5, 16] {
        let mut want = vec![];
        for i in 0..t {
            l.run("d_q8_glu", (rows / 8, 1), 256, &Q8GluArgs { gw: pw1, gs: ps1, uw: pw2, us: ps2, x: px + (i * k * 4) as Ptr, mid: gd, k: k as i32, rows: rows as i32 });
            want.extend(l.get::<f32>(gd, rows));
        }
        l.run("p_q8_glu", (rows / 8, 1), 256, &P8GluArgs { gw: pw1, gs: ps1, uw: pw2, us: ps2, x: px, mid: gp, k: k as i32, rows: rows as i32, t: t as i32 });
        ok &= l.get::<f32>(gp, t * rows) == want;
    }
    let fw = l.nums(rows * k, 1.0);
    let pfw = l.up(&fw);
    let fd = l.room(rows * 4);
    let fp = l.room(VT * rows * 4);
    for t in [1usize, 2, 5, 16] {
        let mut want = vec![];
        for i in 0..t {
            l.run("d_f32_rows", (rows / 8, 1), 256, &F32RowsArgs { w: pfw, x: px + (i * k * 4) as Ptr, y: fd, k: k as i32, rows: rows as i32 });
            want.extend(l.get::<f32>(fd, rows));
        }
        l.run("p_f32_rows", (rows.div_ceil(32), t.div_ceil(16)), 256, &PF32Args { w: pfw, x: px, y: fp, k: k as i32, rows: rows as i32, t: t as i32 });
        ok &= l.get::<f32>(fp, t * rows) == want;
    }
    let hw: Vec<u16> = (0..rows * k).map(|_| 0x3C00u16 ^ (l.next() as u16 & 0x03FF)).collect();
    let phw = l.up(&hw);
    let hd = l.room(rows * 4);
    let hp = l.room(VT * rows * 4);
    for t in [2usize, 5, 16] {
        let mut want = vec![];
        for i in 0..t {
            l.run("d_head_bf16", (rows.div_ceil(32), 1), 256, &HeadArgs { w: phw, x: px + (i * k * 4) as Ptr, y: hd, k: k as i32, rows: rows as i32, scale: 1.0 });
            want.extend(l.get::<f32>(hd, rows));
        }
        l.run("p_head_bf16", (rows.div_ceil(32), 1), 256, &PHeadArgs { w: phw, x: px, y: hp, k: k as i32, rows: rows as i32, t: t as i32, scale: 1.0, stride: rows as i32 });
        ok &= l.get::<f32>(hp, t * rows) == want;
    }
    let ihc_w = WIDE;
    let st0: Vec<f32> = (0..16 * ihc_w).map(|_| l.num()).collect();
    let cur0: Vec<f32> = (0..16 * H).map(|_| l.num()).collect();
    let mix0: Vec<f32> = (0..16 * 8).map(|_| l.num()).collect();
    let (pst0, pcur0, pmix0) = (l.up(&st0), l.up(&cur0), l.up(&mix0));
    let st_d = l.room(16 * ihc_w * 4);
    let st_p = l.room(16 * ihc_w * 4);
    for t in [2usize, 5, 16] {
        l.s.copy_h2d(st_d, st0.as_ptr() as _, t * ihc_w * 4);
        l.s.copy_h2d(st_p, st0.as_ptr() as _, t * ihc_w * 4);
        for i in 0..t {
            l.run("d_ihc_post", (1, 1), 256, &IhcPostArgs { st: st_d + (i * ihc_w * 4) as Ptr, cur: pcur0 + (i * H * 4) as Ptr, post: pmix0 + (i * 8 * 4 + 16) as Ptr, n: H as i32, t: 1 });
        }
        l.run("p_ihc_post", (t, 1), 256, &PIhcPostArgs { st: st_p, cur: pcur0, mix: pmix0, n: H as i32, t: t as i32 });
        ok &= l.get::<f32>(st_d, t * ihc_w) == l.get::<f32>(st_p, t * ihc_w);
    }
    let turns = l.up(&rope_turns(10_000.0));
    let pos: Vec<i32> = (0..16).flat_map(|i| [(100 + i) as i32, 0, 0]).collect();
    let ppos = l.up(&pos);
    let (n, stride, off) = (4usize, 64usize, 0usize);
    let rx: Vec<f32> = (0..16 * n * stride).map(|_| l.num()).collect();
    let rd = l.up(&rx);
    let rp = l.up(&rx);
    for t in [2usize, 5, 16] {
        for i in 0..t {
            l.run("d_rope", (n, 1), 32, &RopeArgs { x: rd + (i * n * stride * 4) as Ptr, turns, pos: 0, p0: 100 + i as i32, p1: 0, p2: 0, n: n as i32, stride: stride as i32, off: off as i32, mrope: 0 });
        }
        l.run("p_rope", (t, 1), 32, &PRopeArgs { x: rp, turns, pos: ppos, p0: 0, p1: 0, p2: 0, n: n as i32, stride: stride as i32, off: off as i32, mrope: 0, t: t as i32 });
        ok &= l.get::<f32>(rd, t * n * stride) == l.get::<f32>(rp, t * n * stride);
    }
    let src: Vec<u16> = (0..VT * KEY_LEN).map(|_| l.next() as u16).collect();
    let psrc = l.up(&src);
    let pdst = l.room(512 * KEY_LEN * 2);
    l.run("p_kv_store", (((16 * KEY_LEN) as usize).div_ceil(256), 1), 256, &PKvStoreArgs { src: psrc, dst: pdst, pos0: 508, n: 16, slots: 512 });
    let got = l.get::<u16>(pdst, 512 * KEY_LEN);
    let mut copy_ok = true;
    for t in 0..16 { let slot = (508 + t) % 512; copy_ok &= (0..KEY_LEN).all(|i| got[slot * KEY_LEN + i] == src[t * KEY_LEN + i]); }
    ok &= copy_ok;
    l.told("prompt p_* kernels match decode d_* bit for bit (1..33 tokens)", ok, "q8, q8_glu, f32_rows, head, ihc_post, rope, kv_store".into());
    for p in [pw1, pw2, px, pd, pp, gd, gp, pfw, fd, fp, phw, hd, hp, pst0, pcur0, pmix0, st_d, st_p, turns, ppos, rd, rp, psrc, pdst] { hip::free(p); }
}

fn any_experts(l: &mut Lab) {
    println!("Format-agnostic experts");
    use super::{any, iq, maths};
    use crate::gguf::{IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, IQ4_NL, IQ4_XS, Q2_K, Q3_K, Q4_K, Q8_0};
    for types in [[Q2_K, Q2_K, Q2_K], [Q2_K, Q2_K, Q3_K], [Q3_K, Q3_K, Q3_K], [Q3_K, Q3_K, IQ4_XS], [Q3_K, Q3_K, Q4_K], [Q3_K, Q3_K, Q2_K], [IQ4_XS, IQ4_XS, Q3_K], [IQ4_XS, IQ4_XS, IQ4_XS],
        [IQ2_S, IQ2_S, IQ3_S], [IQ2_XXS, IQ2_XXS, IQ2_S], [IQ2_S, IQ2_S, IQ3_XXS], [IQ2_XXS, IQ2_XXS, IQ3_XXS], [IQ2_XS, IQ2_XS, IQ2_XXS], [IQ2_XXS, IQ2_S, IQ2_XS], [IQ3_XXS, IQ3_XXS, IQ4_NL], [IQ2_XS, Q4_K, Q8_0]] {
        let held = types.map(any::expert_own);
        let kind = any::kind(held).unwrap();
        let mut slot = vec![0u8; any::used(kind)];
        for which in 0..3 {
            let ty = types[which];
            let nb = (LAT * XM) / 256;
            for i in 0..nb {
                let mut raw: Vec<u8> = (0..kq::bytes(ty)).map(|_| l.next() as u8).collect();
                for at in if iq::form(ty).is_some() { vec![0] } else { kq::halves_at(ty) } {
                    let h = f32_to_f16(0.0005 + (l.next() % 100) as f32 * 0.00002);
                    raw[at..at + 2].copy_from_slice(&h.to_le_bytes());
                }
                let pos = i * 256;
                let to = any::parts_of(slot.as_mut_ptr(), kind, which);
                unsafe { kq::put(ty, held[which], &raw, to, pos / 256, |j| any::seat(which, pos + j * 32)) };
            }
        }
        let x = l.nums(LAT, 4.0);
        let (pw, px, pmid, py) = (l.up(&slot), l.up(&x), l.room(XM * 4), l.room(LAT * 4));
        let groups = l.up(&[PGroupDesc { w: pw, off: 0, cnt: 1 }]);
        let toks = l.up(&[0i32]);
        let dsts = l.up(&[0i32]);
        l.run("p_groups_s1_any", (XM / 32, 1), 192, &PGroups1Args { groups, toks, x: px, mid: pmid, kind: kind as i32 });
        l.run("p_groups_s2_any", (LAT / 64, 1), 192, &PGroups2Args { groups, dsts, mid: pmid, y: py, kind: kind as i32 });
        let got = l.get::<f32>(py, LAT);
        let mut want = vec![0f32; LAT];
        let mut tmp = Vec::new();
        unsafe { maths::expert(maths::E { p: slot.as_ptr(), kind: maths::ANY + kind, more: std::ptr::null() }, &[x.as_ptr()], &[want.as_mut_ptr()], &mut tmp) };
        l.near(&format!("p_groups any kind {types:?} against CPU maths::expert"), &got, &wide(&want), 5e-5);
        let x7 = l.nums(7 * LAT, 4.0);
        let px7 = l.up(&x7);
        let (pm7, py7) = (l.room(7 * XM * 4), l.room(7 * KX * LAT * 4));
        let g7 = l.up(&[PGroupDesc { w: pw, off: 0, cnt: 7 }]);
        let t7: Vec<i32> = (0..7).map(|i| (i * KX) as i32).collect();
        let (pt7, pd7) = (l.up(&t7), l.up(&t7));
        l.run("p_groups_s1_any", (XM / 32, 1), 192, &PGroups1Args { groups: g7, toks: pt7, x: px7, mid: pm7, kind: kind as i32 });
        l.run("p_groups_s2_any", (LAT / 64, 1), 192, &PGroups2Args { groups: g7, dsts: pd7, mid: pm7, y: py7, kind: kind as i32 });
        let got7 = l.get::<f32>(py7, 7 * KX * LAT);
        for j in 0..7 {
            let xv = x7[j * LAT..(j + 1) * LAT].to_vec();
            let mut wv = vec![0f32; LAT];
            let mut tmp = Vec::new();
            unsafe { maths::expert(maths::E { p: slot.as_ptr(), kind: maths::ANY + kind, more: std::ptr::null() }, &[xv.as_ptr()], &[wv.as_mut_ptr()], &mut tmp) };
            let row = t7[j] as usize;
            l.near(&format!("p_groups any kind {types:?} token {j} against CPU maths::expert"), &got7[row * LAT..(row + 1) * LAT], &wide(&wv), 5e-5);
        }
        for p in [px7, pm7, py7, g7, pt7, pd7] { hip::free(p); }
        let off = 4 + KX * 4 + KX * 4;
        let mut route = vec![0u8; 4 + KX * 12];
        for k in 0..KX { route[off + k * 4..off + k * 4 + 4].copy_from_slice(&(-1i32).to_le_bytes()); }
        route[off..off + 4].copy_from_slice(&0i32.to_le_bytes());
        let proute = l.up(&route);
        let (pm2, po2) = (l.room(KX * XM * 4), l.room(KX * LAT * 4));
        l.run("d_experts_shared1_any", (XM / 32, KX), 192, &ExpertsShared1Args { arena: pw, ram: 0, route: proute, x: px, mid: pm2, kind: kind as i32 });
        l.run("d_experts_shared2_any", (LAT / 64, KX), 192, &ExpertsShared2Args { arena: pw, ram: 0, route: proute, mid: pm2, y: po2, kind: kind as i32 });
        let got2 = l.get::<f32>(po2, LAT);
        l.near(&format!("d_experts_shared any kind {types:?} against CPU maths::expert"), &got2, &wide(&want), 5e-5);
        for p in [pw, px, pmid, py, groups, toks, dsts, proute, pm2, po2] { hip::free(p); }
    }
}

fn any_dense(l: &mut Lab) {
    println!("Format-agnostic dense projections");
    #[repr(C)] #[derive(Clone, Copy)] struct PAnyArgs { w: Ptr, x: Ptr, y: Ptr, bias: Ptr, fmt: u32, k: i32, rows: i32, t: i32, stride: i32, scale: f32 }
    #[repr(C)] #[derive(Clone, Copy)] struct PAnyGluArgs { gw: Ptr, uw: Ptr, x: Ptr, mid: Ptr, gfmt: u32, ufmt: u32, k: i32, rows: i32, t: i32 }
    const K: usize = 256;
    const R: usize = 4;
    const T: usize = 3;
    let x = l.nums(T * K, 1.0);
    let px = l.up(&x);
    let bias = l.nums(R, 0.2);
    let pb = l.up(&bias);
    for ty in [crate::gguf::BF16, crate::gguf::Q2_K, crate::gguf::Q3_K, crate::gguf::Q4_K, crate::gguf::IQ4_XS] {
        let (w, vals): (Vec<u8>, Vec<f64>) = if ty == crate::gguf::BF16 {
            let mut raw = vec![0u16; R * K];
            for i in 0..R * K { raw[i] = ((l.num() * 0.01).to_bits() >> 16) as u16; }
            (raw.iter().flat_map(|v| v.to_le_bytes()).collect(), raw.iter().map(|&v| bf16_to_f32(v) as f64).collect())
        } else {
            let mut w = vec![0u8; kq::size(ty, R * K)];
            let part = kq::parts_in(ty, w.as_mut_ptr(), R * K);
            let mut vals = Vec::with_capacity(R * K);
            for i in 0..(R * K / 256) {
                let mut raw: Vec<u8> = (0..kq::bytes(ty)).map(|_| l.next() as u8).collect();
                for at in kq::halves_at(ty) { let h = f32_to_f16(0.0005 + (l.next() % 100) as f32 * 0.00002); raw[at..at + 2].copy_from_slice(&h.to_le_bytes()); }
                vals.extend(kq::values(ty, &raw).into_iter().map(|v| v as f64));
                unsafe { kq::store(ty, &kq::read(ty, &raw), part, i, |c| i * 8 + c) };
            }
            (w, vals)
        };
        let pw = l.up(&w);
        let py = l.room(T * R * 4);
        l.run("p_any", (R.div_ceil(8), 1), 256, &PAnyArgs { w: pw, x: px, y: py, bias: pb, fmt: ty, k: K as i32, rows: R as i32, t: T as i32, stride: R as i32, scale: 1.0 });
        let got = l.get::<f32>(py, T * R);
        let mut want = vec![0f64; T * R];
        for t in 0..T { for r in 0..R {
            let mut acc = 0f64;
            for i in 0..K { acc += vals[r * K + i] * x[t * K + i] as f64; }
            want[t * R + r] = acc + bias[r] as f64;
        } }
        l.near(&format!("p_any fmt {ty} against row values"), &got, &want, 2e-4);
        let (g, u) = (&w[..], &w[..]);
        let pg = l.up(g);
        let pu = l.up(u);
        let pmid = l.room(T * R * 4);
        l.run("p_any_glu", (R.div_ceil(8), 1), 256, &PAnyGluArgs { gw: pg, uw: pu, x: px, mid: pmid, gfmt: ty, ufmt: ty, k: K as i32, rows: R as i32, t: T as i32 });
        let gotm = l.get::<f32>(pmid, T * R);
        let mut wantm = vec![0f64; T * R];
        for t in 0..T { for r in 0..R {
            let mut acc = 0f64;
            for i in 0..K { acc += vals[r * K + i] * x[t * K + i] as f64; }
            wantm[t * R + r] = plain::silu(acc) * acc;
        } }
        l.near(&format!("p_any_glu fmt {ty} against row values"), &gotm, &wantm, 3e-4);
        for p in [pw, pg, pu, py, pmid] { hip::free(p); }
    }
    hip::free(px); hip::free(pb);
}

/// p_q8_glu_wmma equals the two-pass gate and up kernels bit for bit.
fn q8_glu_wmma(l: &mut Lab) {
    println!("GLU projection on the matrix units");
    const K: usize = 64;
    for rows in [1536usize, 13824] {
        let g = q8_make(l, rows, K);
        let u = q8_make(l, rows, K);
        let (pgw, pgs) = q8_upload(l, &g, rows, K);
        let (puw, pus) = q8_upload(l, &u, rows, K);
        for t in [1usize, 7, 128] {
            let x: Vec<f32> = (0..t * K).map(|_| l.num()).collect();
            let px = l.up(&x);
            let (pgot, pwant) = (l.room(t * rows * 4), l.room(t * rows * 4));
            l.run("p_q8_wmma", (t.div_ceil(128), rows.div_ceil(256)), 256, &P8Args { w: pgw, s: pgs, x: px, y: pwant, bias: 0, k: K as i32, rows: rows as i32, t: t as i32, scale: 1.0 });
            l.run("p_q8_glu_up_wmma", (t.div_ceil(128), rows.div_ceil(128)), 128, &P8GluArgs { gw: pgw, gs: pgs, uw: puw, us: pus, x: px, mid: pwant, k: K as i32, rows: rows as i32, t: t as i32 });
            l.run("p_q8_glu_wmma", (t.div_ceil(128), rows.div_ceil(128)), 256, &P8GluArgs { gw: pgw, gs: pgs, uw: puw, us: pus, x: px, mid: pgot, k: K as i32, rows: rows as i32, t: t as i32 });
            let (got, want) = (l.get::<u32>(pgot, t * rows), l.get::<u32>(pwant, t * rows));
            l.told(&format!("p_q8_glu_wmma: {t} tokens x {rows} rows match gate + up bit for bit"), got == want, format!("{} words", got.len()));
            for p in [px, pgot, pwant] { hip::free(p); }
        }
        for p in [pgw, puw] { hip::free(p); }
    }
}

/// The attention of a prompt, 32 heads per workgroup, against the kernels before it: only the weights are rounded otherwise.
fn attn_wmma(l: &mut Lab) {
    println!("Attention of a prompt: 32 heads per workgroup");
    let sinks: Vec<f32> = (0..HEADS_SWA).map(|_| l.num() * 2.0).collect();
    let psinks = l.up(&sinks);
    let sv_slot = tiled_q8_make(l, HEADS_SWA, VAL_MLA, KVR);
    let sv_total = HEADS_SWA * VAL_MLA * KVR;
    let psv = l.up(&sv_slot);
    let pout = l.room(HEADS_SWA * VAL_MLA * 4);
    let pwork = l.room(HEADS_SWA * SWA_RING * 4);
    let qraw: Vec<f32> = (0..HEADS_SWA * KEY_LEN).map(|_| l.num()).collect();
    for w in [1usize, 16, 511, 512] {
        let pos0 = w - 1;
        let ring_bits: Vec<u16> = (0..pos0.max(1) * KEY_LEN).map(|_| f32_to_f16(l.num())).collect();
        let fresh_bits: Vec<u16> = (0..KEY_LEN).map(|_| f32_to_f16(l.num())).collect();
        let (pring, pfresh) = (l.up(&ring_bits), l.up(&fresh_bits));
        let starts = [0i32];
        let pstarts = l.up(&starts);
        let (pq8, pq16) = (l.up(&qraw), l.up(&qraw));
        l.run("p_attn_swa_wmma", (HEADS_SWA / 8, 1), 256, &PAttnSwaArgs { q: pq8, ring: pring, fresh: pfresh, sinks: psinks, vw: psv, vs: psv + sv_total as Ptr, out: pout, work: pwork, starts: pstarts, pos0: pos0 as i32, t: 1 });
        l.run("p_attn_swa_wide", (HEADS_SWA / 32, 1), 1024, &PAttnSwaArgs { q: pq16, ring: pring, fresh: pfresh, sinks: psinks, vw: psv, vs: psv + sv_total as Ptr, out: pout, work: pwork, starts: pstarts, pos0: pos0 as i32, t: 1 });
        let latent = |l: &Lab, p| (0..HEADS_SWA).flat_map(|h| l.get::<f32>(p + (h * KEY_LEN * 4) as Ptr, KVR)).collect::<Vec<f32>>();
        let (want, got) = (latent(l, pq8).iter().map(|&x| x as f64).collect::<Vec<_>>(), latent(l, pq16));
        l.near(&format!("p_attn_swa_wide at window {w}"), &got, &want, 1e-3);
        for p in [pring, pfresh, pstarts, pq8, pq16] { hip::free(p); }
    }
    // Several tokens of a prompt whose windows begin at every place of a tile, both kernels against the same in f64.
    for (pos0, t) in [(0usize, 40usize), (500, 40), (1017, 33), (2000, 1)] {
        let rows = |n: usize, l: &mut Lab| -> Vec<f32> { (0..n * KEY_LEN).map(|_| f16_to_f32(f32_to_f16(l.num()))).collect() };
        let keys = rows(pos0 + t, l);
        let bits: Vec<u16> = keys.iter().map(|&x| f32_to_f16(x)).collect();
        let (pring, pfresh) = (l.up(&bits[..pos0.max(1) * KEY_LEN]), l.up(&bits[pos0 * KEY_LEN..]));
        let starts: Vec<i32> = (0..t).map(|i| (pos0 + i).saturating_sub(SWA - 1) as i32).collect();
        let pstarts = l.up(&starts);
        let q: Vec<f32> = (0..t * HEADS_SWA * KEY_LEN).map(|_| l.num() * 2.0).collect();
        let mut want = vec![0f64; t * HEADS_SWA * KVR];
        for (i, w) in want.chunks_mut(KVR).enumerate() {
            let (x, h) = (i / HEADS_SWA, i % HEADS_SWA);
            let cells = starts[x] as usize..pos0 + x + 1;
            let row = |c: usize| &keys[c * KEY_LEN..][..KEY_LEN];
            let score: Vec<f64> = cells.clone().map(|c| q[i * KEY_LEN..][..KEY_LEN].iter().zip(row(c)).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() / 16.0).collect();
            let top = score.iter().fold(sinks[h] as f64, |a, &b| a.max(b));
            let sum = (sinks[h] as f64 - top).exp() + score.iter().map(|s| (s - top).exp()).sum::<f64>();
            for (c, s) in cells.zip(&score) { let p = (s - top).exp() / sum; for (d, o) in w.iter_mut().enumerate() { *o += p * row(c)[d] as f64; } }
        }
        let (p64, p32) = (l.up(&q), l.up(&q));
        let args = |q| PAttnSwaArgs { q, ring: pring, fresh: pfresh, sinks: psinks, vw: psv, vs: psv + sv_total as Ptr, out: pout, work: pwork, starts: pstarts, pos0: pos0 as i32, t: t as i32 };
        l.run("p_swa_tiles", ((pos0 + t).div_ceil(16) - pos0.saturating_sub(SWA - 1) / 16, 1), 256, &args(p64));
        l.run("p_attn_swa_64", (t, 1), 1024, &args(p64));
        l.run("p_attn_swa_wide", (HEADS_SWA / 32, t), 1024, &args(p32));
        for (name, p) in [("p_attn_swa_64", p64), ("p_attn_swa_wide", p32)] {
            let all = l.get::<f32>(p, t * HEADS_SWA * KEY_LEN);
            let got: Vec<f32> = all.chunks(KEY_LEN).flat_map(|r| r[..KVR].to_vec()).collect();
            let (e, n) = got.iter().zip(&want).fold((0f64, 0f64), |s, (&g, &w)| (s.0 + (g as f64 - w).powi(2), s.1 + w * w));
            l.near(&format!("{name}: {t} tokens from {pos0} against f64, error {:.2e} of the whole", (e / n).sqrt()), &got, &want, 1e-3);
        }
        for p in [pring, pfresh, pstarts, p64, p32] { hip::free(p); }
    }
    hip::free(psinks); hip::free(psv); hip::free(pout); hip::free(pwork);
    // Sparse: bounded tiles against the unbounded kernel at the pool boundaries.
    let ctx_cells = 64usize;
    let cache_bits: Vec<u16> = (0..ctx_cells * KEY_LEN).map(|_| f32_to_f16(l.num())).collect();
    let pcache = l.up(&cache_bits);
    let qs: Vec<f32> = (0..HEADS_SPARSE * KEY_LEN).map(|_| l.num()).collect();
    let ssinks: Vec<f32> = (0..HEADS_SPARSE).map(|_| l.num() * 2.0).collect();
    let pssinks = l.up(&ssinks);
    let sv_slot = tiled_q8_make(l, HEADS_SPARSE, VAL_MLA, KVR);
    let sv_total = HEADS_SPARSE * VAL_MLA * KVR;
    let psv = l.up(&sv_slot);
    let psout = l.room(HEADS_SPARSE * VAL_MLA * 4);
    for pos in [0usize, 3, 4, 5, 2047] {
        let nc = TOP_K;
        let n = (pos / KPOOL).min(nc);
        let mut cells = vec![u32::MAX; nc];
        for c in 0..n * KPOOL { cells[c] = ((c * 7 + 3) % ctx_cells) as u32; }
        for j in 0..KPOOL { cells[nc - KPOOL + j] = ((j * 11 + pos + 1) % ctx_cells) as u32; }
        let pcells = l.up(&cells);
        let (pqb, pqu) = (l.up(&qs), l.up(&qs));
        l.run("p_attn_sparse_wmma", (HEADS_SPARSE / 4, 1), 256, &PAttnSparseArgs { q: pqb, cache: pcache, cells: pcells, sinks: pssinks, vw: psv, vs: psv + sv_total as Ptr, out: psout, n_cells: nc as i32, pos0: pos as i32, t: 1 });
        l.run("p_attn_sparse_wide", (1, 1), 1024, &PAttnSparseArgs { q: pqu, cache: pcache, cells: pcells, sinks: pssinks, vw: psv, vs: psv + sv_total as Ptr, out: psout, n_cells: nc as i32, pos0: pos as i32, t: 1 });
        let latent = |l: &Lab, p| (0..HEADS_SPARSE).flat_map(|h| l.get::<f32>(p + (h * KEY_LEN * 4) as Ptr, KVR)).collect::<Vec<f32>>();
        let (want, got) = (latent(l, pqb).iter().map(|&x| x as f64).collect::<Vec<_>>(), latent(l, pqu));
        l.near(&format!("p_attn_sparse_wide at position {pos}"), &got, &want, 1e-3);
        for p in [pcells, pqb, pqu] { hip::free(p); }
    }
    for p in [pcache, pssinks, psv, psout] { hip::free(p); }
}

/// p_embed and the head-batched p_rope equal the per-item kernels bit for bit.
fn batched(l: &mut Lab) {
    println!("Batched host-side kernels");
    const ROWS: usize = 64;
    let block = 34usize;
    let mut table = vec![0u8; ROWS * (H / 32) * block];
    for r in 0..ROWS {
        for b in 0..H / 32 {
            let at = (r * (H / 32) + b) * block;
            table[at..at + 2].copy_from_slice(&f32_to_f16(1e-4 + (l.next() % 100) as f32 * 1e-5).to_le_bytes());
            for i in 0..32 { table[at + 2 + i] = (l.next() % 201) as i32 as i8 as u8 - 100; }
        }
    }
    let ptab = l.up(&table);
    for t in [1usize, 33, 4096] {
        let ids: Vec<u32> = (0..t).map(|_| l.next() % ROWS as u32).collect();
        let pids = l.up(&ids);
        let (yd, yp) = (l.room(t * 4 * H * 4), l.room(t * 4 * H * 4));
        for i in 0..t { l.run("d_embed", (1, 1), 128, &EmbedArgs { table: ptab, y: yd + (i * 4 * H * 4) as Ptr, row: ids[i] }); }
        l.run("p_embed", (t, 1), 128, &PEmbedArgs { table: ptab, ids: pids, y: yp, t: t as i32 });
        let (gd, gp) = (l.get::<u32>(yd, t * 4 * H), l.get::<u32>(yp, t * 4 * H));
        l.told(&format!("p_embed: {t} rows match per-row d_embed bit for bit"), gd == gp, format!("{} words", gd.len()));
        for p in [pids, yd, yp] { hip::free(p); }
    }
    hip::free(ptab);
    let turns = rope_turns(ROPE_BASE);
    let pt = l.up(&turns);
    for (t, heads) in [(1usize, 1usize), (64, 1), (1, 64), (25, 40)] {
        let stride = KEY_MLA;
        let off = NOPE;
        let x: Vec<f32> = (0..t * heads * stride).map(|_| l.num()).collect();
        let pos: Vec<i32> = (0..t).flat_map(|i| [100 + i as i32, 7 + i as i32, 3 + i as i32]).collect();
        let (pxd, pxp, ppos) = (l.up(&x), l.up(&x), l.up(&pos));
        for i in 0..t {
            for h in 0..heads {
                l.run("d_rope", (1, 1), 32, &RopeArgs { x: pxd + ((i * heads + h) * stride * 4) as Ptr, turns: pt, pos: ppos + (i * 12) as Ptr, p0: 0, p1: 0, p2: 0, n: 1, stride: stride as i32, off: off as i32, mrope: 1 });
            }
        }
        l.run("p_rope", (t, 1), 32, &PRopeArgs { x: pxp, turns: pt, pos: ppos, p0: 0, p1: 0, p2: 0, n: heads as i32, stride: stride as i32, off: off as i32, mrope: 1, t: t as i32 });
        let (gd, gp) = (l.get::<u32>(pxd, t * heads * stride), l.get::<u32>(pxp, t * heads * stride));
        l.told(&format!("p_rope: {t} tokens x {heads} heads match per-head d_rope bit for bit"), gd == gp, format!("{} words", gd.len()));
        for p in [pxd, pxp, ppos] { hip::free(p); }
    }
    hip::free(pt);
}

/// How long the small kernels take that every layer launches for a single token, one launch after the other.
fn pace(l: &mut Lab) {
    println!("Microseconds per launch for one token");
    let (st, f, w, x) = (l.nums(WIDE, 1.0), l.nums(8 * WIDE, 0.02), l.nums(H, 1.0), l.nums(4 * H, 1.0));
    let (pst, pf, pw, px) = (l.up(&st), l.up(&f), l.up(&w), l.up(&x));
    let (ps, pb, py, pm) = (l.up(&[0.9f32, 1.3]), l.up(&[0.1f32; 8]), l.room(64 * H * 4), l.room(64 * 4));
    let router = l.nums(EXPERTS * H, 0.01);
    let router = l.up(&router);
    fn each<A: Copy>(l: &Lab, name: &str, groups: (u32, u32), local: u32, a: &A) {
        let (k, n) = (l.m.get(name), 2000);
        for _ in 0..200 { l.s.launch(k, groups, local, a); }
        l.s.sync();
        let t = Instant::now();
        for _ in 0..n { l.s.launch(k, groups, local, a); }
        let sent = t.elapsed().as_secs_f64();
        l.s.sync();
        println!("  {name:24} {:6.1}   (the processor needs {:.1} to launch it)", t.elapsed().as_secs_f64() * 1e6 / n as f64, sent * 1e6 / n as f64);
    }
    each(l, "d_ihc_pre", (1, 1), 256, &IhcPreArgs { h: pst, f: pf, scale: ps, base: pb, cur: py, mix: pm, n: H as i32, t: 1 });
    each(l, "d_rms_norm", (1, 1), 256, &RmsArgs { x: px, w: pw, y: py, n: H as i32, rows: 1, eps: NORM_EPS_ });
    each(l, "p_sandwich", (1, 1), 256, &PSandwichArgs { x: px, w: pw, st: pst, mix: pm, n: H as i32, t: 1 });
    #[repr(C)] #[derive(Clone, Copy)] struct Rows { w: Ptr, x: Ptr, y: Ptr, k: i32, rows: i32 }
    each(l, "d_f32_rows", ((EXPERTS / 8) as u32, 1), 256, &Rows { w: router, x: px, y: py, k: H as i32, rows: EXPERTS as i32 });
    // choosing the experts, with and without some that are not on the card, and the look at the next layer's
    #[repr(C)] #[derive(Clone, Copy)] struct RouteShareArgs { logits: Ptr, bias: Ptr, x: Ptr, table: Ptr, route: Ptr, mail: Ptr, seq: u32, batch: u32, cpu: f32, gpu: f32, begin: f32 }
    #[repr(C)] #[derive(Clone, Copy)] struct LookArgs { logits: Ptr, was: Ptr, bias: Ptr, now: Ptr, next: Ptr, fixed: Ptr, mail: Ptr, seq: u32, rate: f32 }
    let (logits, bias, lat) = (l.nums(EXPERTS, 2.0), l.nums(EXPERTS, 0.1), l.nums(LATENT, 1.0));
    let (pl, pbi, pla, route) = (l.up(&logits), l.up(&bias), l.up(&lat), l.room(4096));
    let (here, away) = (l.up(&vec![0i32; EXPERTS]), l.up(&vec![-1i32; EXPERTS]));
    let mail = hip::host_alloc(8192, true);
    for (what, table) in [("all on the card", here), ("none on the card", away)] {
        println!("  {what}:");
        each(l, "d_route_share", (1, 1), 32, &RouteShareArgs { logits: pl, bias: pbi, x: pla, table, route, mail: mail as Ptr, seq: 1, batch: 1, cpu: 45.0, gpu: 90.0, begin: 12.0 });
    }
    each(l, "d_look", (1, 1), 32, &LookArgs { logits: pl, was: pl, bias: pbi, now: pl, next: pbi, fixed: pbi, mail: mail as Ptr, seq: 1, rate: 0.03 });
    // sparse attention with every cell taken, as in a chat of more than 2,048 tokens
    let cache = l.up(&vec![0x2C00u16; 2 * TOP_K * KEY_LEN]);
    let cells = l.up(&(0..TOP_K as u32).map(|c| c * 2).collect::<Vec<u32>>());
    let (q, sinks, vb) = (l.nums(HEADS_SPARSE * KEY_LEN, 1.0), l.nums(HEADS_SPARSE, 0.7), tiled_q8_make(l, HEADS_SPARSE, VAL_MLA, KVR));
    let (pq, psi, pv, po) = (l.up(&q), l.up(&sinks), l.up(&vb), l.room(HEADS_SPARSE * VAL_MLA * 4));
    each(l, "d_attn_sparse", (HEADS_SPARSE as u32, 1), 1024, &AttnSparseArgs { q: pq, cache, cells, sinks: psi, vw: pv, vs: pv + (HEADS_SPARSE * VAL_MLA * KVR) as Ptr, out: po, n_cells: TOP_K as i32 });
    let (wq, wsi, wv) = (l.nums(HEADS_SWA * KEY_LEN, 1.0), l.nums(HEADS_SWA, 0.7), tiled_q8_make(l, HEADS_SWA, VAL_MLA, KVR));
    let (pwq, pws, pwv, pwo) = (l.up(&wq), l.up(&wsi), l.up(&wv), l.room(HEADS_SWA * VAL_MLA * 4));
    each(l, "d_attn_swa", (HEADS_SWA as u32, 1), 1024, &AttnSwaArgs { q: pwq, ring: cache, sinks: pws, vw: pwv, vs: pwv + (HEADS_SWA * VAL_MLA * KVR) as Ptr, out: pwo, work: 0, pos: 2000, start: 2001 - SWA as i32 });
    // the largest matrix of a layer, 53 MB: 59 microseconds at the 900 GB/s that the memory of an RX 7900 XTX gives at best
    #[repr(C)] #[derive(Clone, Copy)] struct Q8 { w: Ptr, s: Ptr, x: Ptr, y: Ptr, k: i32, rows: i32, scale: f32, bias: Ptr }
    let big = q8_make(l, HEADS_SWA * VAL_MLA, H);
    let pbig = l.up(&big);
    each(l, "d_q8", ((HEADS_SWA * VAL_MLA / 8) as u32, 1), 256, &Q8 { w: pbig, s: pbig + (HEADS_SWA * VAL_MLA * H) as Ptr, x: px, y: py, k: H as i32, rows: (HEADS_SWA * VAL_MLA) as i32, scale: 1.0, bias: 0 });
    for p in [pwq, pws, pwv, pwo, pbig] { hip::free(p); }
    hip::host_free(mail);
    for p in [pl, pbi, pla, route, here, away, cache, cells, pq, psi, pv, po] { hip::free(p); }
    for p in [pst, pf, pw, px, ps, pb, py, pm, router] { hip::free(p); }
}

/// The draft model's own kernels, the look at the next layer's experts, and what the card does if the processor never answers.
fn guessing(l: &mut Lab) {
    #[repr(C)] #[derive(Clone, Copy)] struct LookArgs { logits: Ptr, was: Ptr, bias: Ptr, now: Ptr, next: Ptr, fixed: Ptr, mail: Ptr, seq: u32, rate: f32 }
    #[repr(C)] #[derive(Clone, Copy)] struct DFlyAttnArgs { q: Ptr, cache: Ptr, cells: Ptr, sinks: Ptr, vw: Ptr, vs: Ptr, out: Ptr, n_hist: i32, pos: i32, t: i32, vfmt: u32 }
    #[repr(C)] #[derive(Clone, Copy)] struct FuseArgs { h: Ptr, fused: Ptr, gate: Ptr, gate1: Ptr, gate2: Ptr, q: i32 }
    #[repr(C)] #[derive(Clone, Copy)] struct TakeArgs { red: Ptr, token: Ptr, slot: Ptr, mode: i32 }
    #[repr(C)] #[derive(Clone, Copy)] struct ConfArgs { hidden: Ptr, low: Ptr, w: Ptr, bias: Ptr, out: Ptr, scale: f32 }
    #[repr(C)] #[derive(Clone, Copy)] struct EmbedArgs { table: Ptr, ids: Ptr, y: Ptr, t: i32, fmt: u32 }
    #[repr(C)] #[derive(Clone, Copy)] struct MergeArgs { route: Ptr, gpu: Ptr, cpu: Ptr, flag: Ptr, y: Ptr, seq: u32, batch: u32, lost: Ptr }
    println!("Guessing");
    let sigmoid = |x: f64| 1.0 / (1.0 + (-x).exp());
    const T: usize = 3;
    // d_look: the mails as in graph.rs
    const MAIL: usize = 8192;
    const HINT: usize = 6400;
    let (logits, was, bias, now, next, fixed) = (l.nums(EXPERTS, 2.0), l.nums(EXPERTS, 2.0), l.nums(EXPERTS, 0.2), l.nums(T * EXPERTS, 2.0), l.nums(EXPERTS, 0.2), l.nums(EXPERTS, 0.3));
    let (pl, pw, pb, pn, px, pf, pm) = (l.up(&logits), l.up(&was), l.up(&bias), l.up(&now), l.up(&next), l.up(&fixed), l.room(T * MAIL));
    l.run("d_look", (T, 1), 32, &LookArgs { logits: pl, was: pw, bias: pb, now: pn, next: px, fixed: pf, mail: pm, seq: 77, rate: 0.03 });
    let mails = l.get::<u32>(pm, T * MAIL / 4);
    let (mut good, mut off) = (true, 0f64);
    for t in 0..T {
        let key: Vec<f64> = (0..EXPERTS).map(|e| sigmoid((now[t * EXPERTS + e] + next[e]) as f64) + fixed[e] as f64).collect();
        let mut order: Vec<usize> = (0..EXPERTS).collect();
        order.sort_by(|&a, &b| key[b].total_cmp(&key[a]).then(a.cmp(&b)));
        let mean = key.iter().sum::<f64>() / EXPERTS as f64;
        let dev = (key.iter().map(|k| k * k).sum::<f64>() / EXPERTS as f64 - mean * mean).sqrt();
        let line = (key[order[KX - 1]] + key[order[KX]]) * 0.5;
        let m = &mails[(t * MAIL + HINT) / 4..];
        good &= m[0] == 77;
        for k in 0..2 * KX { good &= m[1 + k] as usize == order[k]; off = off.max((f32::from_bits(m[1 + 2 * KX + k]) as f64 - (key[order[k]] - line) / dev).abs()); }
    }
    l.told("d_look: the next layer's likeliest experts, in order", good && off < 1e-3, format!("off by {off:.1e}"));
    let got = l.get::<f32>(pb, EXPERTS);
    let want: Vec<f64> = (0..EXPERTS).map(|e| bias[e] as f64 + 0.03 * (logits[e] as f64 - was[e] as f64 - bias[e] as f64)).collect();
    l.near("d_look: the running average", &got, &want, 1e-5);
    // the draft model's attention: cells of the chat, some of them not yet written, then the block's own rows
    let (ctx, pos) = (12usize, 6usize);
    let rows = f16_vec_bits(&l.nums(ctx * KEY_LEN, 1.0));
    let mut cells = vec![u32::MAX; TOP_K];
    for (i, &c) in [5u32, 0, 7, 2, 6].iter().enumerate() { cells[i * 5 + i % 3] = c; } // 6 and 7 do not count
    let (q, sinks, vb) = (l.nums(T * HEADS_SPARSE * KEY_LEN, 1.0), l.nums(HEADS_SPARSE, 0.7), tiled_q8_make(l, HEADS_SPARSE, VAL_MLA, KVR));
    let (pq, ps, pv, pr, pc, po) = (l.up(&q), l.up(&sinks), l.up(&vb), l.up(&rows), l.up(&cells), l.room(T * HEADS_SPARSE * VAL_MLA * 4));
    l.run("p_dfly_attn", (HEADS_SPARSE, T), 1024, &DFlyAttnArgs { q: pq, cache: pr, cells: pc, sinks: ps, vw: pv, vs: pv + (HEADS_SPARSE * VAL_MLA * KVR) as Ptr, out: po, n_hist: TOP_K as i32, pos: pos as i32, t: T as i32, vfmt: 0 });
    let got = l.get::<f32>(po, T * HEADS_SPARSE * VAL_MLA);
    let want: Vec<f64> = (0..T).flat_map(|t| {
        let keys: Vec<Vec<f64>> = cells.iter().map(|&c| c as usize).filter(|&c| c < pos).chain(pos..=pos + t).map(|c| rows[c * KEY_LEN..(c + 1) * KEY_LEN].iter().map(|&b| f16_to_f32(b) as f64).collect()).collect();
        let vals: Vec<Vec<f64>> = keys.iter().map(|k| k[..KVR].to_vec()).collect();
        attn_ref(&q[t * HEADS_SPARSE * KEY_LEN..][..HEADS_SPARSE * KEY_LEN], HEADS_SPARSE, &keys, &vals, &sinks, &vb)
    }).collect();
    l.near("p_dfly_attn: the chat's cells and the block's own rows", &got, &want, 5e-5);
    // what goes into the first three places of a block
    let (h, fused, gates) = (l.nums(4 * H, 1.0), l.nums(H, 1.0), l.nums(3 * H, 1.0));
    let (ph, pfu, pg) = (l.up(&h), l.up(&fused), l.up(&gates));
    l.run("d_dfly_fuse", (1, 1), 256, &FuseArgs { h: ph, fused: pfu, gate: pg, gate1: pg + (H * 4) as Ptr, gate2: pg + (2 * H * 4) as Ptr, q: 4 });
    let got = l.get::<f32>(ph, 4 * H);
    let want: Vec<f64> = (0..4 * H).map(|i| h[i] as f64 + if i < 3 * H { gates[i] as f64 * fused[i % H] as f64 } else { 0.0 }).collect();
    l.near("d_dfly_fuse", &got, &want, 1e-5);
    // the best of 64 groups
    let red: Vec<[u32; 4]> = (0..128).map(|i| [(l.num() * 9.0).to_bits(), 1000 + i, 0, 0]).collect();
    let (pred, pt) = (l.up(&red), l.room(256));
    let mut good = true;
    for (mode, from) in [(0, 0usize), (2, 64)] {
        l.run("d_dfly_take", (1, 1), 32, &TakeArgs { red: pred, token: pt, slot: pt + 4, mode });
        let want = red[from..from + 64].iter().max_by(|a, b| f32::from_bits(a[0]).total_cmp(&f32::from_bits(b[0]))).unwrap()[1];
        good &= l.get::<u32>(pt, 2) == [want, want];
    }
    l.told("d_dfly_take: the best, drawn or not", good, String::new());
    // how sure the guess is
    let (hidden, low, w) = (l.nums(H, 1.0), l.nums(128, 1.0), l.nums(H + 128, 0.02));
    let (phi, plo, pwc, pbi) = (l.up(&hidden), l.up(&low), l.up(&w), l.up(&[0.3f32]));
    l.run("d_dfly_conf", (1, 1), 256, &ConfArgs { hidden: phi, low: plo, w: pwc, bias: pbi, out: pt, scale: 0.7 });
    let want = sigmoid((0..H).map(|i| w[i] as f64 * hidden[i] as f64).sum::<f64>() + (0..128).map(|i| w[H + i] as f64 * low[i] as f64 * 0.7f32 as f64).sum::<f64>() + 0.3f32 as f64);
    let got = l.get::<f32>(pt, 1);
    l.near("d_dfly_conf", &got, &[want], 1e-5);
    // rows of the word table as the file has them
    let table: Vec<u8> = (0..5 * H / 32).flat_map(|_| { let s = f32_to_f16(1e-3 + (l.next() % 100) as f32 * 1e-5); let q: Vec<u8> = (0..32).map(|_| l.next() as u8).collect(); s.to_le_bytes().into_iter().chain(q).collect::<Vec<u8>>() }).collect();
    let ids = [4u32, 0, 3];
    let (pta, pid, py) = (l.up(&table), l.up(&ids), l.room(T * H * 4));
    l.run("d_draft_embed", (T, 1), 128, &EmbedArgs { table: pta, ids: pid, y: py, t: T as i32, fmt: 0 });
    let got = l.get::<f32>(py, T * H);
    let want: Vec<f64> = ids.iter().flat_map(|&r| table[r as usize * H / 32 * 34..][..H / 32 * 34].chunks_exact(34).flat_map(|b| { let s = f16_to_f32(u16::from_le_bytes([b[0], b[1]])) as f64; b[2..].iter().map(move |&q| q as i8 as f64 * s) })).collect();
    l.near("d_draft_embed", &got, &want, 1e-6);
    for p in [pl, pw, pb, pn, px, pf, pm, pq, ps, pv, pr, pc, po, ph, pfu, pg, pred, pt, phi, plo, pwc, pbi, pta, pid] { hip::free(p); }
    // A processor that never answers: the numbers become NaN well before Windows would restart the driver. With an answer they are right.
    let mut route = vec![0u32; 1 + 3 * KX];
    route[0] = 1;
    for k in 0..KX { route[1 + KX + k] = (1.0f32 / KX as f32).to_bits(); route[1 + 2 * KX + k] = if k == 0 { u32::MAX } else { k as u32 }; }
    let (gpu, cpu) = (l.nums(KX * LATENT, 1.0), l.nums(LATENT, 1.0));
    let (pro, pgp, pcp) = (l.up(&route), l.up(&gpu), l.up(&cpu));
    let flag = hip::host_alloc(128, true);
    let lost = flag as Ptr + 64;
    unsafe { (*(lost as *const std::sync::atomic::AtomicU32)).store(0, std::sync::atomic::Ordering::SeqCst) };
    for answered in [true, false] {
        unsafe { (*(flag as *const std::sync::atomic::AtomicU32)).store(if answered { 5 } else { 4 }, std::sync::atomic::Ordering::SeqCst) };
        let t = Instant::now();
        l.run("d_merge_shared", (LATENT.div_ceil(256), 1), 256, &MergeArgs { route: pro, gpu: pgp, cpu: pcp, flag: flag as Ptr, y: py, seq: 5, batch: 1, lost });
        let ms = t.elapsed().as_millis();
        let got = l.get::<f32>(py, LATENT);
        if answered {
            let want: Vec<f64> = (0..LATENT).map(|i| cpu[i] as f64 + (1..KX).map(|k| gpu[k * LATENT + i] as f64 / KX as f64).sum::<f64>()).collect();
            l.near("d_merge_shared with the processor's answer", &got, &want, 1e-5);
        } else { l.told("d_merge_shared gives up if the processor never answers", got.iter().all(|x| x.is_nan()) && (1000..1700).contains(&ms), format!("after {ms} ms")); }
    }
    // Only the first wait takes that long: with 41 layers, each waiting for itself, Windows would have restarted the driver long ago.
    let t = Instant::now();
    for _ in 0..41 { l.run("d_merge_shared", (LATENT.div_ceil(256), 1), 256, &MergeArgs { route: pro, gpu: pgp, cpu: pcp, flag: flag as Ptr, y: py, seq: 5, batch: 1, lost }); }
    let ms = t.elapsed().as_millis();
    l.told("d_merge_shared: the layers after that do not wait", l.get::<f32>(py, LATENT).iter().all(|x| x.is_nan()) && ms < 200, format!("41 in {ms} ms"));
    hip::host_free(flag);
    for p in [pro, pgp, pcp, py] { hip::free(p); }
}

pub fn run() -> Result<(), String> {
    let t0 = Instant::now();
    let mut l = Lab::new()?;
    norms_and_ihc(&mut l);
    engram(&mut l);
    routing(&mut l);
    q8_kernels(&mut l);
    q8_glu_wmma(&mut l);
    batched(&mut l);
    attn_wmma(&mut l);
    experts(&mut l);
    any_experts(&mut l);
    any_dense(&mut l);
    head(&mut l);
    rope(&mut l);
    mla_prep(&mut l);
    attention(&mut l);
    indexer(&mut l);
    selection(&mut l);
    engine_helpers(&mut l);
    vision(&mut l);
    prompt_parity(&mut l);
    guessing(&mut l);
    pace(&mut l);
    let r = runtime();
    let vi = verify_indexer()?;
    println!("  {vi}");
    let vs = verify_share()?;
    println!("  {vs}");
    println!("{} s", t0.elapsed().as_secs());
    if !l.fail { r } else { Err("a kernel does not compute what it should".into()) }
}
