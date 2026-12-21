// The thread pool that computes experts which are not in VRAM. The maths of each model is in its experts.rs.
use std::arch::x86_64::*;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex};

#[cfg(target_feature = "avx512f")]
pub unsafe fn half_to_f32(src: *const u16, dst: *mut f32, n: usize) {
    for i in (0..n).step_by(16) { _mm512_storeu_ps(dst.add(i), _mm512_cvtph_ps(_mm256_loadu_si256(src.add(i) as _))); }
}
/// The AVX2 build (CPUs without AVX-512): the same rows, 8 floats at a time.
#[cfg(not(target_feature = "avx512f"))]
pub unsafe fn half_to_f32(src: *const u16, dst: *mut f32, n: usize) {
    let mut i = 0;
    while i + 8 <= n { _mm256_storeu_ps(dst.add(i), _mm256_cvtph_ps(_mm_loadu_si128(src.add(i) as _))); i += 8; }
    while i < n { *dst.add(i) = crate::gguf::f16_to_f32(*src.add(i)); i += 1; }
}
/// y += a * x
#[cfg(target_feature = "avx512f")]
pub unsafe fn axpy(a: f32, x: *const f32, y: *mut f32, n: usize) {
    let a = _mm512_set1_ps(a);
    for i in (0..n).step_by(16) { _mm512_storeu_ps(y.add(i), _mm512_fmadd_ps(a, _mm512_loadu_ps(x.add(i)), _mm512_loadu_ps(y.add(i)))); }
}
#[cfg(not(target_feature = "avx512f"))]
pub unsafe fn axpy(a: f32, x: *const f32, y: *mut f32, n: usize) {
    let av = a;
    let a = _mm256_set1_ps(a);
    let mut i = 0;
    while i + 8 <= n { _mm256_storeu_ps(y.add(i), _mm256_fmadd_ps(a, _mm256_loadu_ps(x.add(i)), _mm256_loadu_ps(y.add(i)))); i += 8; }
    while i < n { *y.add(i) += av * *x.add(i); i += 1; }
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

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn GetCurrentThread() -> isize;
    fn SetThreadPriority(t: isize, p: i32) -> i32;
    fn SetThreadAffinityMask(t: isize, mask: usize) -> usize;
}
#[cfg(not(windows))]
extern "C" {
    fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u64) -> i32;
    fn setpriority(which: i32, who: u32, prio: i32) -> i32;
}
/// Keeps the calling thread on one physical core, either hardware thread, at raised priority. Pinned to a single hardware
/// thread at normal priority it now and then lost it to another program for a 25 ms time slice, and every token waited.
#[cfg(windows)]
pub fn pin(core: usize) { unsafe { SetThreadAffinityMask(GetCurrentThread(), 3 << (core * 2)); SetThreadPriority(GetCurrentThread(), 2); } }

/// The two hardware threads of physical core `core` (sysfs: "0,16"); fallback, the Windows assumption 2c, 2c + 1.
#[cfg(not(windows))]
fn siblings(core: usize) -> (usize, usize) {
    if let Ok(s) = std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{core}/topology/thread_siblings_list")) {
        let v: Vec<usize> = s.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        if v.len() >= 2 { return (v[0], v[1]); }
        if v.len() == 1 { return (v[0], v[0]); }
    }
    (2 * core, 2 * core + 1)
}
#[cfg(not(windows))]
pub fn pin(core: usize) {
    let (a, b) = siblings(core);
    let mut set = [0u64; 16];
    set[a / 64] |= 1 << (a % 64);
    set[b / 64] |= 1 << (b % 64);
    unsafe {
        // Best effort: the affinity always takes; raising the priority needs CAP_SYS_NICE and is skipped where refused.
        sched_setaffinity(0, std::mem::size_of_val(&set), set.as_ptr());
        setpriority(0, 0, -5);
    }
}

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
