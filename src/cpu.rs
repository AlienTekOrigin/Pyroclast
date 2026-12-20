// The CPU side of the mixture of experts: AVX-512 kernels for experts that are not in VRAM, and the thread pool.
use std::arch::x86_64::*;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex};

pub const L: usize = 768;
pub const I: usize = 4096;
pub const W_NIB: usize = I * L / 2;
pub const W_SCL: usize = I * L / 32;
/// One expert: [W1 nibbles][W1 scales][W2 nibbles][W2 scales], the same bytes in RAM and in VRAM.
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
pub unsafe fn layer2(e: *const u8, inter: *const f32, r0: usize, r1: usize, out: *mut f32) {
    let w = e.add(W_NIB + W_SCL);
    gemv::<128>(w, w.add(W_NIB), inter, r0, r1, out);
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
    let w = e.add(W_NIB + W_SCL);
    let mid: Vec<*const f32> = mid.iter().map(|&m| m as *const f32).collect();
    gemm::<128>(w, w.add(W_NIB), &mid, L, out);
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
