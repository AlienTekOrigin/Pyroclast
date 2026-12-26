// The picture reader of eyes.rs on the processor (--eyes-on cpu): the same 27 layers with AVX-512, for whom no VRAM has to be cleared.
// Matrices lie in RAM as bf16 in panels of 32 outputs, [panel][input][32], and become f32 panel by panel in a core's own cache.
use super::{bytes, full, places, D, ENDS, F, FREQS, HEADS, LAYER, LAYERS, PARTS, PX, TAIL};
use std::arch::x86_64::*;
use std::sync::atomic::{AtomicUsize, Ordering::*};

const HD: usize = D / HEADS;
const P: usize = 32; // outputs of a panel
const M: usize = 14; // tokens the inner loop does at once
const BLOCK: usize = 8 * M; // tokens of a piece of work: with a panel they fit into a core's cache

pub fn able() -> bool { is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512dq") }
fn threads() -> usize { let n = crate::cpu::cores().len(); if n == 0 { 12 } else { n } }

/// Shares a pointer among threads that write different places.
#[derive(Clone, Copy)]
struct Out(*mut f32);
unsafe impl Send for Out {}
unsafe impl Sync for Out {}
impl Out { fn at(self, i: usize) -> *mut f32 { unsafe { self.0.add(i) } } }

/// Runs `f(0)` to `f(n - 1)` on all cores, each thread with `room` numbers of its own.
fn spread(n: usize, room: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
    let next = AtomicUsize::new(0);
    let one = || { let mut own = vec![0f32; room + 16]; let o = own.as_ptr().align_offset(64); loop { let i = next.fetch_add(1, Relaxed); if i >= n { break; } f(i, &mut own[o..][..room]); } };
    std::thread::scope(|s| { for _ in 1..threads().min(n) { s.spawn(one); } one(); });
}

/// y[t][32 or 16] = sum over k of x[t][k] * w[k][..] for T tokens; `add`: on top of what is there.
#[target_feature(enable = "avx512f")]
unsafe fn tile<const T: usize, const V: usize>(x: *const f32, xs: usize, w: *const f32, ws: usize, n: usize, y: *mut f32, ys: usize) {
    unsafe {
        let mut c = [[_mm512_setzero_ps(); V]; T];
        for k in 0..n {
            let b: [__m512; V] = std::array::from_fn(|v| _mm512_loadu_ps(w.add(k * ws + v * 16)));
            for t in 0..T {
                let a = _mm512_set1_ps(*x.add(t * xs + k));
                for v in 0..V { c[t][v] = _mm512_fmadd_ps(a, b[v], c[t][v]); }
            }
        }
        for t in 0..T { for v in 0..V { _mm512_storeu_ps(y.add(t * ys + v * 16), c[t][v]); } }
    }
}
/// The same for any number of tokens.
#[target_feature(enable = "avx512f")]
unsafe fn tiles<const V: usize>(t: usize, x: *const f32, xs: usize, w: *const f32, ws: usize, n: usize, y: *mut f32, ys: usize) {
    unsafe {
        let mut i = 0;
        while i + M <= t { tile::<M, V>(x.add(i * xs), xs, w, ws, n, y.add(i * ys), ys); i += M; }
        while i + 4 <= t { tile::<4, V>(x.add(i * xs), xs, w, ws, n, y.add(i * ys), ys); i += 4; }
        while i < t { tile::<1, V>(x.add(i * xs), xs, w, ws, n, y.add(i * ys), ys); i += 1; }
    }
}
/// bf16 -> f32
#[target_feature(enable = "avx512f")]
unsafe fn widen(from: *const u16, to: *mut f32, n: usize) {
    unsafe { for i in (0..n).step_by(16) { _mm512_storeu_ps(to.add(i), _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(_mm256_loadu_si256(from.add(i) as *const __m256i))))); } }
}
#[target_feature(enable = "avx512f")]
fn exp(x: __m512) -> __m512 {
    let x = _mm512_max_ps(x, _mm512_set1_ps(-87.0));
    let n = _mm512_roundscale_ps::<8>(_mm512_mul_ps(x, _mm512_set1_ps(std::f32::consts::LOG2_E)));
    let r = _mm512_fnmadd_ps(n, _mm512_set1_ps(1.428_606_8e-6), _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693_145_75), x));
    let mut p = _mm512_set1_ps(1.0 / 720.0);
    for c in [1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0] { p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(c)); }
    _mm512_scalef_ps(p, n)
}
/// GELU as the layers have it, with tanh.
#[target_feature(enable = "avx512f")]
unsafe fn gelu(y: *mut f32, n: usize) {
    unsafe {
        let one = _mm512_set1_ps(1.0);
        for i in (0..n).step_by(16) {
            let v = _mm512_loadu_ps(y.add(i));
            let u = _mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps(-2.0 * 0.797_884_6), v), _mm512_fmadd_ps(_mm512_mul_ps(v, v), _mm512_set1_ps(0.044715), one));
            // 0.5 + 0.5 tanh(a) = 1 / (1 + exp(-2a))
            let u = _mm512_min_ps(u, _mm512_set1_ps(87.0));
            _mm512_storeu_ps(y.add(i), _mm512_div_ps(v, _mm512_add_ps(one, exp(u))));
        }
    }
}
/// The exact GELU of the last step.
fn gelu_exact(v: f32) -> f32 {
    // erfc by W. J. Cody's way of fitting (Numerical Recipes' erfcc in f64: 1.2e-7 of the value everywhere)
    let x = v as f64 * -std::f64::consts::FRAC_1_SQRT_2;
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let p = [0.17087277, -0.82215223, 1.48851587, -1.13520398, 0.27886807, -0.18628806, 0.09678418, 0.37409196, 1.00002368, -1.26551223].into_iter().fold(0.0, |a, c| a * t + c);
    let e = t * (-z * z + p).exp();
    (v as f64 * 0.5 * if x >= 0.0 { e } else { 2.0 - e }) as f32
}
/// y = x normalized, times w, plus w's second half.
fn norm(x: &[f32], w: &[f32], y: &mut [f32], eps: f32) {
    let sum = |f: &dyn Fn(f32) -> f32| x.chunks_exact(16).fold([0f32; 16], |mut a, c| { for i in 0..16 { a[i] += f(c[i]); } a }).iter().sum::<f32>();
    let mean = sum(&|v| v) / D as f32;
    let r = 1.0 / (sum(&|v| (v - mean) * (v - mean)) / D as f32 + eps).sqrt();
    for i in 0..D { y[i] = (x[i] - mean) * r * w[i] + w[D + i]; }
}

pub struct Cpu { w: *mut u8 }
unsafe impl Send for Cpu {}
unsafe impl Sync for Cpu {}

impl Cpu {
    /// Takes the weights as eyes.rs loads them, [output][input], and turns every matrix into panels where it lies.
    pub fn new(w: *mut u8) -> Cpu {
        let mut mats = vec![];
        for l in 0..LAYERS { let mut at = l * LAYER; for p in PARTS { mats.push((at, p.1, p.2)); at += bytes(p); } }
        let mut at = LAYERS * LAYER;
        for p in ENDS { mats.push((at, p.1, p.2)); at += bytes(p); }
        let base = Out(w as *mut f32);
        for (at, i, o) in mats {
            let (i, o) = (full(i), full(o));
            spread(o / P, i * P / 2, |p, tmp| unsafe {
                let m = (base.at(0) as *mut u8).add(at + p * P * i * 2) as *mut u16;
                let tmp = std::slice::from_raw_parts_mut(tmp.as_mut_ptr() as *mut u16, i * P);
                for r in 0..P { for k in 0..i { tmp[k * P + r] = *m.add(r * i + k); } }
                std::ptr::copy_nonoverlapping(tmp.as_ptr(), m, i * P);
            });
        }
        Cpu { w }
    }
    fn floats(&self, at: usize, n: usize) -> &[f32] { unsafe { std::slice::from_raw_parts(self.w.add(at) as *const f32, n) } }
    /// y = x W + bias for the tokens from `t0` on; `inputs` and `outputs` filled up to 32. `own`: room for a panel.
    unsafe fn mul(&self, at: usize, (inputs, outputs): (usize, usize), t: usize, x: *const f32, y: *mut f32, ys: usize, own: *mut f32) {
        let bias = self.floats(at + inputs * outputs * 2, outputs);
        for p in 0..outputs / P {
            unsafe {
                widen((self.w.add(at) as *const u16).add(p * P * inputs), own, inputs * P);
                tiles::<2>(t, x, inputs, own, P, inputs, y.add(p * P), ys);
                for i in 0..t { let o = std::slice::from_raw_parts_mut(y.add(i * ys + p * P), P); for (o, b) in o.iter_mut().zip(&bias[p * P..]) { *o += b; } }
            }
        }
    }

    pub fn read(&self, px: &[f32], first: &[f32], add: &[f32], table: &[f32], (gw, gh): (usize, usize), eps: f32) -> Vec<f32> {
        let n = gw * gh;
        let mut x = vec![0f32; n * D];
        let xo = Out(x.as_mut_ptr());
        // the first layer: `first` has the weights of all outputs for each value of a patch, one panel of D
        spread(n.div_ceil(BLOCK), 0, |c, _| unsafe {
            let (t0, t) = (c * BLOCK, BLOCK.min(n - c * BLOCK));
            for v in (0..D).step_by(P) { tiles::<2>(t, px.as_ptr().add(t0 * PX), PX, first.as_ptr().add(v), D, PX, xo.at(t0 * D + v), D); }
            for i in t0..t0 + t {
                let o = std::slice::from_raw_parts_mut(xo.at(i * D), D);
                for (o, a) in o.iter_mut().zip(add) { *o += a; }
                places(table, gw, gh, i % gw, i / gw, o);
            }
        });
        let side = gw.max(gh);
        let rot: Vec<(f32, f32)> = (0..side * FREQS).map(|i| { let f = (i / FREQS) as f64 * 10000f64.powf(-((i % FREQS) as f64) / FREQS as f64); (f.cos() as f32, f.sin() as f32) }).collect();
        let np = n.next_multiple_of(P);
        // queries [head][patch][72]; keys [head][panel of 32 patches][72][32]; values [head][patch][80]
        let (mut q, mut k, mut v) = (vec![0f32; n * D], vec![0f32; HEADS * np * HD], vec![0f32; HEADS * n * 80]);
        let (qo, ko, vo) = (Out(q.as_mut_ptr()), Out(k.as_mut_ptr()), Out(v.as_mut_ptr()));
        let mut h = vec![0f32; n * D];
        let ho = Out(h.as_mut_ptr());
        let up = full(F);
        for l in 0..LAYERS {
            let mut at = l * LAYER;
            let mat = PARTS.map(|m| { let p = at; at += bytes(m); p });
            let (n1, n2) = (self.floats(at, 2 * D), self.floats(at + 2 * D * 4, 2 * D));
            // queries, keys and values
            spread(n.div_ceil(BLOCK), D * P + BLOCK * D + BLOCK * 3 * D, |c, own| unsafe {
                let (t0, t) = (c * BLOCK, BLOCK.min(n - c * BLOCK));
                let (panel, rest) = own.split_at_mut(D * P);
                let (nx, y) = rest.split_at_mut(BLOCK * D);
                for i in 0..t { norm(std::slice::from_raw_parts(xo.at((t0 + i) * D), D), n1, &mut nx[i * D..][..D], eps); }
                self.mul(mat[0], (D, 3 * D), t, nx.as_ptr(), y.as_mut_ptr(), 3 * D, panel.as_mut_ptr());
                for i in 0..t {
                    let (p, y) = (t0 + i, &y[i * 3 * D..][..3 * D]);
                    for hd in 0..HEADS {
                        let (a, b, c) = (&y[hd * HD..][..HD], &y[D + hd * HD..][..HD], &y[2 * D + hd * HD..][..HD]);
                        for f in 0..36 {
                            let (cs, sn) = rot[if f < 18 { p / gw } else { p % gw } * FREQS + f % 18];
                            *qo.at((hd * n + p) * HD + f) = a[f] * cs - a[f + 36] * sn;
                            *qo.at((hd * n + p) * HD + f + 36) = a[f + 36] * cs + a[f] * sn;
                            let to = (hd * np + p / P * P) * HD + p % P;
                            *ko.at(to + f * P) = b[f] * cs - b[f + 36] * sn;
                            *ko.at(to + (f + 36) * P) = b[f + 36] * cs + b[f] * sn;
                        }
                        std::ptr::copy_nonoverlapping(c.as_ptr(), vo.at((hd * n + p) * 80), HD);
                    }
                }
            });
            // every patch looks at all: h = [patch][head][72]
            const LOOK: usize = M;
            let per = n.div_ceil(LOOK);
            spread(per * HEADS, LOOK * np + LOOK * 80, |c, own| unsafe {
                let (hd, t0) = (c / per, c % per * LOOK);
                let t = LOOK.min(n - t0);
                let (s, o) = own.split_at_mut(LOOK * np);
                let key = ko.at(hd * np * HD);
                for p in 0..np / P { tiles::<2>(t, qo.at((hd * n + t0) * HD), HD, key.add(p * P * HD), P, HD, s.as_mut_ptr().add(p * P), np); }
                let z: [f32; LOOK] = std::array::from_fn(|i| if i < t { soft(&mut s[i * np..][..np], n) } else { 0.0 });
                let val = vo.at(hd * n * 80);
                for c in [0, 32] { tiles::<2>(t, s.as_ptr(), np, val.add(c), 80, n, o.as_mut_ptr().add(c), 80); }
                tiles::<1>(t, s.as_ptr(), np, val.add(64), 80, n, o.as_mut_ptr().add(64), 80);
                for i in 0..t { for e in 0..HD { *ho.at((t0 + i) * D + hd * HD + e) = o[i * 80 + e] * z[i]; } }
            });
            // what they saw goes on top, then the wide layers
            spread(n.div_ceil(BLOCK), up * P + BLOCK * D + BLOCK * up, |c, own| unsafe {
                let (t0, t) = (c * BLOCK, BLOCK.min(n - c * BLOCK));
                let (panel, rest) = own.split_at_mut(up * P);
                let (nx, y) = rest.split_at_mut(BLOCK * D);
                let sum = |from: &[f32]| for i in 0..t * D { *xo.at(t0 * D + i) += from[i]; };
                self.mul(mat[1], (D, D), t, ho.at(t0 * D), nx.as_mut_ptr(), D, panel.as_mut_ptr());
                sum(nx);
                for i in 0..t { norm(std::slice::from_raw_parts(xo.at((t0 + i) * D), D), n2, &mut nx[i * D..][..D], eps); }
                self.mul(mat[2], (D, up), t, nx.as_ptr(), y.as_mut_ptr(), up, panel.as_mut_ptr());
                gelu(y.as_mut_ptr(), t * up);
                self.mul(mat[3], (up, D), t, y.as_ptr(), nx.as_mut_ptr(), D, panel.as_mut_ptr());
                sum(nx);
            });
        }
        // four patches become one, then the model's own width
        let (cells, w, wide) = (n / 4, gw / 2, full(ENDS[0].1));
        let last = self.floats(LAYERS * LAYER + TAIL - 2 * D * 4, 2 * D);
        let mut out = vec![0f32; cells * super::H];
        let oo = Out(out.as_mut_ptr());
        spread(cells.div_ceil(BLOCK), wide * P + 2 * BLOCK * wide, |c, own| unsafe {
            let (t0, t) = (c * BLOCK, BLOCK.min(cells - c * BLOCK));
            let (panel, rest) = own.split_at_mut(wide * P);
            let (a, b) = rest.split_at_mut(BLOCK * wide);
            for i in 0..t {
                let m = t0 + i;
                let at = m / w * 2 * gw + m % w * 2;
                for j in 0..4 { norm(std::slice::from_raw_parts(xo.at((at + (j >> 1) * gw + (j & 1)) * D), D), last, &mut a[(i * 4 + j) * D..][..D], eps); }
            }
            self.mul(LAYERS * LAYER, (wide, wide), t, a.as_ptr(), b.as_mut_ptr(), wide, panel.as_mut_ptr());
            for v in &mut b[..t * wide] { *v = gelu_exact(*v); }
            self.mul(LAYERS * LAYER + bytes(ENDS[0]), (wide, super::H), t, b.as_ptr(), oo.at(t0 * super::H), super::H, panel.as_mut_ptr());
        });
        out
    }
}
/// Scores become weights relative to the best one, zeros behind the `n`th; returns one over their sum.
#[target_feature(enable = "avx512f")]
unsafe fn soft(s: &mut [f32], n: usize) -> f32 {
    unsafe {
        s[n..].fill(f32::NEG_INFINITY);
        let p = s.as_mut_ptr();
        let mut m = _mm512_set1_ps(f32::NEG_INFINITY);
        for i in (0..s.len()).step_by(16) { m = _mm512_max_ps(m, _mm512_loadu_ps(p.add(i))); }
        let m = _mm512_set1_ps(_mm512_reduce_max_ps(m));
        let (scale, mut z) = (_mm512_set1_ps(1.0 / (HD as f32).sqrt()), _mm512_setzero_ps());
        for i in (0..s.len()).step_by(16) { let e = exp(_mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(p.add(i)), m), scale)); z = _mm512_add_ps(z, e); _mm512_storeu_ps(p.add(i), e); }
        s[n..].fill(0.0);
        1.0 / _mm512_reduce_add_ps(z)
    }
}
