// The CPU side of the mixture of experts: AVX-512 kernels for experts that are not in VRAM, and the thread pool.
use std::arch::x86_64::*;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex};

pub const L: usize = 768;
pub const I: usize = 4096;
pub const W_NIB: usize = I * L / 2;
pub const W_SCL: usize = I * L / 32;
/// One expert: [W1 nibbles][W1 scales][W2 nibbles][W2 scales], the same bytes in RAM and in VRAM.
///
/// The activation between W1 and W2 is a squared ReLU: about 84% of its results are exactly zero, and then that column of W2 does
/// not matter. So W2 lies column by column, and only the columns that count are ever read. In pieces of 128 rows: a column is 64
/// bytes, byte i = row i (low nibble) and row i + 64 (high). A block of 32 columns shares 128 scales, four at a time for the rows
/// 2i, 2i + 1, 2i + 64, 2i + 65.
pub const SLOT: usize = 2 * (W_NIB + W_SCL);

static LUT: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];

/// (16 tanh(x / 16))^2 for x > 0, else 0.
#[inline(always)]
unsafe fn act16(x: __m512) -> __m512 {
    let s = _mm512_set1_ps;
    let t = _mm512_mul_ps(x, s(-0.125)); // -2 (x / 16)
    let n = _mm512_roundscale_ps::<0>(_mm512_mul_ps(t, s(std::f32::consts::LOG2_E)));
    let r = _mm512_fnmadd_ps(n, s(-2.121_944_4e-4), _mm512_fnmadd_ps(n, s(0.693_359_4), t));
    let mut p = s(1.0 / 5040.0);
    for c in [1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0] { p = _mm512_fmadd_ps(p, r, s(c)); }
    p = _mm512_mul_ps(p, r); // e^r - 1
    let k = _mm512_scalef_ps(s(1.0), n);
    let em1 = _mm512_fmadd_ps(p, k, _mm512_sub_ps(k, s(1.0))); // e^t - 1
    let th = _mm512_div_ps(em1, _mm512_add_ps(em1, s(2.0))); // -tanh(x / 16)
    let y = _mm512_mul_ps(th, s(16.0));
    _mm512_maskz_mul_ps(_mm512_cmp_ps_mask::<_CMP_GT_OQ>(x, _mm512_setzero_ps()), y, y)
}
pub unsafe fn act(y: *mut f32, n: usize) {
    for i in (0..n).step_by(16) { _mm512_storeu_ps(y.add(i), act16(_mm512_loadu_ps(y.add(i)))); }
}

#[inline(always)]
unsafe fn scales(s: *const u8, n: usize, out: *mut f32) {
    for b in (0..n).step_by(8) {
        let e = _mm256_cvtepu8_epi32(_mm_loadl_epi64(s.add(b) as _));
        _mm256_storeu_ps(out.add(b), _mm256_castsi256_ps(_mm256_slli_epi32::<23>(e)));
    }
}

/// y[r] = W[r] . x for rows r0..r1 of an MXFP4 matrix with KB blocks of 32 columns. FP32 accumulation.
#[inline(always)]
unsafe fn gemv<const KB: usize>(w: *const u8, s: *const u8, x: *const f32, r0: usize, r1: usize, y: *mut f32) {
    let lut = _mm512_loadu_ps(LUT.as_ptr());
    let mut sc = [0f32; 128];
    for r in r0..r1 {
        let p = w.add(r * KB * 16);
        scales(s.add(r * KB), KB, sc.as_mut_ptr());
        let mut a = [_mm512_setzero_ps(); 4];
        for b in (0..KB).step_by(4) {
            for j in 0..4 {
                let q = _mm512_cvtepu8_epi32(_mm_loadu_si128(p.add((b + j) * 16) as _));
                let lo = _mm512_permutexvar_ps(q, lut); // uses the low 4 bits
                let hi = _mm512_permutexvar_ps(_mm512_srli_epi32::<4>(q), lut);
                let xp = x.add((b + j) * 32);
                let d = _mm512_fmadd_ps(hi, _mm512_loadu_ps(xp.add(16)), _mm512_mul_ps(lo, _mm512_loadu_ps(xp)));
                a[j] = _mm512_fmadd_ps(d, _mm512_set1_ps(*sc.get_unchecked(b + j)), a[j]);
            }
        }
        *y.add(r) = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a[0], a[1]), _mm512_add_ps(a[2], a[3])));
    }
}
/// Rows r0..r1 of the first layer of one expert, activation included.
pub unsafe fn layer1(e: *const u8, lat: *const f32, r0: usize, r1: usize, inter: *mut f32) {
    gemv::<24>(e, e.add(W_NIB), lat, r0, r1, inter);
    act(inter.add(r0), r1 - r0);
}
pub const ROWS: usize = 128; // rows of W2 in one piece
pub const PIECES: usize = L / ROWS;
/// Piece `q` of the second layer: rows q * 128 .. + 128. Reads only the columns whose input is not zero.
pub unsafe fn layer2(e: *const u8, inter: *const f32, q: usize, out: *mut f32) {
    let w = e.add(W_NIB + W_SCL + q * I * 64);
    let s = e.add(2 * W_NIB + W_SCL + q * I / 32 * ROWS);
    let mut list = [0i32; I + 16];
    let mut n = 0;
    let mut c = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    for i in (0..I).step_by(16) {
        let k = _mm512_cmp_ps_mask::<_CMP_NEQ_UQ>(_mm512_loadu_ps(inter.add(i)), _mm512_setzero_ps());
        _mm512_storeu_si512(list.as_mut_ptr().add(n) as _, _mm512_maskz_compress_epi32(k, c));
        n += k.count_ones() as usize;
        c = _mm512_add_epi32(c, _mm512_set1_epi32(16));
    }
    const AHEAD: usize = 40; // columns
    for &c in &list[..n.min(AHEAD)] { _mm_prefetch::<_MM_HINT_T0>(w.add(c as usize * 64) as _); }
    let lut = _mm512_loadu_ps(LUT.as_ptr());
    let mut acc = [[_mm512_setzero_ps(); 8]; 4];
    let mut i = 0;
    while i < n {
        let b = list[i] as usize / 32;
        let mut a = [_mm512_setzero_ps(); 8];
        while i < n && list[i] as usize / 32 == b {
            let c = list[i] as usize;
            if i + AHEAD < n { _mm_prefetch::<_MM_HINT_T0>(w.add(list[i + AHEAD] as usize * 64) as _); }
            let (p, x) = (w.add(c * 64), _mm512_set1_ps(*inter.add(c)));
            for j in 0..4 {
                let v = _mm512_cvtepu8_epi32(_mm_load_si128(p.add(j * 16) as _));
                a[j] = _mm512_fmadd_ps(_mm512_permutexvar_ps(v, lut), x, a[j]); // uses the low 4 bits
                a[4 + j] = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32::<4>(v), lut), x, a[4 + j]);
            }
            i += 1;
        }
        let to = &mut acc[b & 3];
        for h in 0..2 {
            let v = _mm512_load_si512(s.add(b * ROWS + h * 64) as _);
            for (k, v) in [_mm512_cvtepi32_epi16(v), _mm512_cvtepi32_epi16(_mm512_srli_epi32::<16>(v))].into_iter().enumerate() {
                for (l, v) in [_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v)].into_iter().enumerate() {
                    let scale = _mm512_castsi512_ps(_mm512_slli_epi32::<23>(_mm512_cvtepu8_epi32(v)));
                    let j = k * 4 + h * 2 + l;
                    to[j] = _mm512_fmadd_ps(a[j], scale, to[j]);
                }
            }
        }
    }
    for j in 0..8 {
        _mm512_storeu_ps(out.add(q * ROWS + j * 16), _mm512_add_ps(_mm512_add_ps(acc[0][j], acc[1][j]), _mm512_add_ps(acc[2][j], acc[3][j])));
    }
}
/// Brings W2 from the order of the file (rows of blocks: one scale, then 16 bytes for 32 columns) into the one above.
pub unsafe fn pack2(src: *const u8, dst: *mut u8) {
    let low = _mm_set1_epi8(15);
    for q in 0..PIECES {
        for b in 0..I / 32 {
            let from = |r: usize| src.add(((q * ROWS + r) * (I / 32) + b) * 17);
            let to = dst.add(q * I * 64 + b * 32 * 64);
            for g in 0..4 {
                let (mut x, mut y) = ([_mm_setzero_si128(); 16], [_mm_setzero_si128(); 16]);
                for i in 0..16 {
                    let (u, v) = (_mm_loadu_si128(from(g * 16 + i).add(1) as _), _mm_loadu_si128(from(g * 16 + i + 64).add(1) as _));
                    x[i] = _mm_or_si128(_mm_and_si128(u, low), _mm_slli_epi16::<4>(_mm_and_si128(v, low)));
                    y[i] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16::<4>(u), low), _mm_andnot_si128(low, v));
                }
                for (m, first) in [(&mut x, 0), (&mut y, 16)] {
                    for _ in 0..4 { // four perfect shuffles turn rows into columns
                        let o = *m;
                        for i in 0..8 { m[2 * i] = _mm_unpacklo_epi8(o[i], o[i + 8]); m[2 * i + 1] = _mm_unpackhi_epi8(o[i], o[i + 8]); }
                    }
                    for i in 0..16 { _mm_storeu_si128(to.add((first + i) * 64 + g * 16) as _, m[i]); }
                }
            }
            let sc = dst.add(W_NIB + q * I / 32 * ROWS + b * ROWS);
            for i in 0..32 { for (k, r) in [2 * i, 2 * i + 1, 2 * i + 64, 2 * i + 65].into_iter().enumerate() { *sc.add(i * 4 + k) = *from(r); } }
        }
    }
}

/// Y[t][r] = W[r] . X[t] for several tokens: each weight row is decoded once into L1.
#[inline(always)]
unsafe fn gemm<const KB: usize>(w: *const u8, s: *const u8, x: &[*const f32], rows: usize, y: &[*mut f32]) {
    let lut = _mm512_loadu_ps(LUT.as_ptr());
    #[repr(align(64))]
    struct Row([f32; 4096]);
    let mut row = Row([0.0; 4096]);
    let rp = row.0.as_mut_ptr();
    let mut sc = [0f32; 128];
    let k = KB * 32;
    for r in 0..rows {
        let p = w.add(r * KB * 16);
        scales(s.add(r * KB), KB, sc.as_mut_ptr());
        for b in 0..KB {
            let l = _mm512_mul_ps(lut, _mm512_set1_ps(*sc.get_unchecked(b)));
            let q = _mm512_cvtepu8_epi32(_mm_loadu_si128(p.add(b * 16) as _));
            _mm512_store_ps(rp.add(b * 32), _mm512_permutexvar_ps(q, l));
            _mm512_store_ps(rp.add(b * 32 + 16), _mm512_permutexvar_ps(_mm512_srli_epi32::<4>(q), l));
        }
        let mut t = 0;
        while t < x.len() {
            let m = (x.len() - t).min(4);
            let mut a = [[_mm512_setzero_ps(); 4]; 4];
            for c in (0..k).step_by(64) {
                let v = [_mm512_load_ps(rp.add(c)), _mm512_load_ps(rp.add(c + 16)), _mm512_load_ps(rp.add(c + 32)), _mm512_load_ps(rp.add(c + 48))];
                for j in 0..m {
                    let xp = (*x.get_unchecked(t + j)).add(c);
                    for q in 0..4 { a[j][q] = _mm512_fmadd_ps(v[q], _mm512_loadu_ps(xp.add(q * 16)), a[j][q]); }
                }
            }
            for j in 0..m {
                let v = _mm512_add_ps(_mm512_add_ps(a[j][0], a[j][1]), _mm512_add_ps(a[j][2], a[j][3]));
                *(*y.get_unchecked(t + j)).add(r) = _mm512_reduce_add_ps(v);
            }
            t += m;
        }
    }
}
/// One whole expert for many tokens. `lat[t]` and `out[t]` are 768 floats each.
pub unsafe fn expert(e: *const u8, lat: &[*const f32], out: &[*mut f32], tmp: &mut Vec<f32>) {
    tmp.resize(lat.len() * I, 0.0);
    let base = tmp.as_mut_ptr();
    let mid: Vec<*mut f32> = (0..lat.len()).map(|t| base.add(t * I)).collect();
    gemm::<24>(e, e.add(W_NIB), lat, I, &mid);
    for m in &mid { act(*m, I); }
    for q in 0..PIECES { for (m, o) in mid.iter().zip(out) { layer2(e, *m, q, *o); } }
}

pub unsafe fn half_to_f32(src: *const u16, dst: *mut f32, n: usize) {
    for i in (0..n).step_by(16) { _mm512_storeu_ps(dst.add(i), _mm512_cvtph_ps(_mm256_loadu_si256(src.add(i) as _))); }
}
/// y += a * x
pub unsafe fn axpy(a: f32, x: *const f32, y: *mut f32, n: usize) {
    let a = _mm512_set1_ps(a);
    for i in (0..n).step_by(16) { _mm512_storeu_ps(y.add(i), _mm512_fmadd_ps(a, _mm512_loadu_ps(x.add(i)), _mm512_loadu_ps(y.add(i)))); }
}

// ---------------------------------------------------------------- thread pool
type Job = *const (dyn Fn(usize) + Sync);
struct Shared {
    next: AtomicU64, // job number << 32 | next task: one word, so a late thread can never take a task of another job
    job: std::cell::UnsafeCell<(Job, usize)>,
    done: AtomicUsize,
    hot: AtomicBool, // spin between jobs instead of sleeping
    lock: Mutex<()>,
    wake: Condvar,
}
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

#[derive(Clone)]
pub struct Pool { s: Arc<Shared> }

#[link(name = "kernel32")]
extern "system" {
    fn GetCurrentThread() -> isize;
    fn SetThreadPriority(t: isize, p: i32) -> i32;
    fn SetThreadAffinityMask(t: isize, mask: usize) -> usize;
}
/// Keeps the calling thread on one physical core, either hardware thread, at raised priority. Pinned to a single hardware
/// thread at normal priority it now and then lost it to another program for a 25 ms time slice, and every token waited.
pub fn pin(core: usize) { unsafe { SetThreadAffinityMask(GetCurrentThread(), 3 << (core * 2)); SetThreadPriority(GetCurrentThread(), 2); } }

impl Pool {
    /// `threads` workers including the caller of `run`.
    pub fn new(threads: usize) -> Pool {
        fn none(_: usize) {}
        let s = Arc::new(Shared {
            next: AtomicU64::new(0), job: std::cell::UnsafeCell::new((&none as &(dyn Fn(usize) + Sync) as Job, 0)),
            done: AtomicUsize::new(0), hot: AtomicBool::new(false), lock: Mutex::new(()), wake: Condvar::new(),
        });
        for c in 1..threads {
            let s = s.clone();
            std::thread::Builder::new().name(format!("expert {c}")).spawn(move || {
                pin(c);
                let mut seen = 0u64;
                loop {
                    let mut spins = 0u32;
                    while s.next.load(Acquire) >> 32 == seen {
                        _mm_pause();
                        spins += 1;
                        if spins > 2000 && !s.hot.load(Relaxed) {
                            let g = s.lock.lock().unwrap();
                            if s.next.load(Acquire) >> 32 == seen && !s.hot.load(Relaxed) { drop(s.wake.wait(g).unwrap()); }
                        }
                    }
                    seen = s.next.load(Acquire) >> 32;
                    let (job, n) = unsafe { std::ptr::read_volatile(s.job.get()) };
                    work(&s, seen, job, n);
                }
            }).unwrap();
        }
        Pool { s }
    }
    pub fn hot(&self, on: bool) {
        self.s.hot.store(on, Relaxed);
        if on { drop(self.s.lock.lock().unwrap()); self.s.wake.notify_all(); }
    }
    /// Runs f(0..n) across the pool and returns when all are done. One caller at a time.
    pub fn run(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        if n == 0 { return; }
        let s = &self.s;
        s.done.store(0, Relaxed);
        let job: Job = unsafe { std::mem::transmute(f as *const _) };
        // Close the old job first, so a late thread that reads the new job's size cannot take a task under the old number.
        s.next.store(s.next.load(Relaxed) | 0xFFFF_FFFF, SeqCst);
        unsafe { std::ptr::write_volatile(s.job.get(), (job, n)) };
        let g = ((s.next.load(Relaxed) >> 32) + 1) & 0xFFFF_FFFF;
        s.next.store(g << 32, Release);
        if !s.hot.load(Relaxed) { drop(s.lock.lock().unwrap()); s.wake.notify_all(); }
        work(s, g, job, n);
        while s.done.load(Acquire) < n { _mm_pause(); }
    }
}
fn work(s: &Shared, g: u64, job: Job, n: usize) {
    loop {
        let v = s.next.load(Acquire);
        if v >> 32 != g || (v & 0xFFFF_FFFF) as usize >= n { return; }
        if s.next.compare_exchange_weak(v, v + 1, AcqRel, Relaxed).is_err() { continue; }
        unsafe { (*job)((v & 0xFFFF_FFFF) as usize) };
        s.done.fetch_add(1, Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn second_layer_by_columns() {
        let mut x = 12345u64;
        let mut rnd = || { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x };
        let src: Vec<u8> = (0..W_SCL * 17).map(|i| if i % 17 == 0 { 110 + (rnd() % 12) as u8 } else { rnd() as u8 }).collect();
        #[repr(align(64))] #[derive(Clone)] struct A([u8; 64]);
        let mut e = vec![A([0; 64]); SLOT / 64];
        let p = e.as_mut_ptr() as *mut u8;
        unsafe { pack2(src.as_ptr(), p.add(W_NIB + W_SCL)) };
        let inter: Vec<f32> = (0..I).map(|_| if rnd() % 6 == 0 { (rnd() % 1000) as f32 / 100.0 } else { 0.0 }).collect();
        let mut out = vec![0f32; L];
        for q in 0..PIECES { unsafe { layer2(p, inter.as_ptr(), q, out.as_mut_ptr()) }; }
        for r in 0..L {
            let want: f64 = (0..I).map(|c| { let b = &src[(r * 128 + c / 32) * 17..]; let v = b[1 + c % 16] >> (c % 32 / 16 * 4) & 15; LUT[v as usize] as f64 * f32::from_bits((b[0] as u32) << 23) as f64 * inter[c] as f64 }).sum();
            assert!((out[r] as f64 - want).abs() < 1e-4 * want.abs().max(0.1), "row {r}: {} instead of {want}", out[r]);
        }
    }
}
