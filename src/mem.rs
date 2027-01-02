// Memory for weights: VRAM in big blocks, RAM in one piece, page-locked as far as Windows allows it.
use crate::hip::{self, Ptr};
use crate::pins;
use std::sync::atomic::Ordering::Relaxed;

/// Bump allocator over 64 MiB VRAM blocks.
pub struct Vram { cur: Ptr, left: usize, pub total: usize, /// only counts: nothing is taken, and what `get` returns is no address
    pub dry: bool }
impl Vram {
    pub fn new() -> Vram { Vram { cur: 0, left: 0, total: 0, dry: false } }
    pub fn counting() -> Vram { Vram { dry: true, ..Vram::new() } }
    pub fn get(&mut self, n: usize) -> Ptr {
        let n = n.next_multiple_of(256);
        let take = |n: usize| if self.dry { 1 << 20 } else { hip::malloc(n) };
        if n >= 8 << 20 { let p = take(n); self.total += n; return p; }
        if n > self.left { self.cur = take(64 << 20); self.left = 64 << 20; self.total += 64 << 20; }
        let p = self.cur;
        self.cur += n as Ptr;
        self.left -= n;
        p
    }
}

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" { fn VirtualAlloc(p: *mut u8, n: usize, kind: u32, prot: u32) -> *mut u8; fn VirtualFree(p: *mut u8, n: usize, kind: u32) -> i32; }
#[cfg(not(windows))]
extern "C" { fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8; fn munmap(addr: *mut u8, len: usize) -> i32; }
/// Releases a block from `big_host`.
fn free_host(p: *mut u8, n: usize) {
    #[cfg(windows)] unsafe { let _ = n; VirtualFree(p, 0, 0x8000) };
    #[cfg(not(windows))] unsafe { munmap(p, n) };
}
/// Stays free below that limit: the loader's and the engine's own page-locked buffers take less than 1 GiB of it. The rest is for the driver.
/// With 1 GiB it gave up at the first calculation (error 719) on a PC with 96 GiB, with 1.3 GiB it worked.
pub const ENGINE_PINS: usize = 2 << 30;
/// Windows limits how much RAM one program may page-lock: 76 GiB on a PC with 96, about 46.5 on one with 64. So what the GPU reads
/// directly comes first, then the experts: they are only ever copied. If not all fit, the draft head's stay behind, which reading a
/// prompt never needs.
pub fn gpu_host(n: usize) -> Result<(*mut u8, Ptr), String> {
    let p = big_host(n)?;
    let at = hip::host_register(p, n).map_err(|e| format!("page-locking RAM: {e}"))?;
    pins::LOCKED.fetch_add(n, Relaxed);
    Ok((p, at))
}
/// Whether gigabytes of experts are page-locked: the first suspect if the driver gives up.
pub static MUCH: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Says how it went: `n` bytes are page-locked, `left` experts are not.
pub fn told(n: usize, left: usize, t: std::time::Instant) {
    if n >= 4 << 30 { MUCH.store(true, std::sync::atomic::Ordering::Relaxed); }
    crate::logging::info_err(format!("page-locked {:.1} GiB of RAM in {:.1} s{}", n as f64 / (1u64 << 30) as f64, t.elapsed().as_secs_f32(),
        if left > 0 { format!("; {}, {left} experts take a detour", if std::env::var_os("PYROCLAST_LOCK").is_some() { "PYROCLAST_LOCK allows no more" } else if pins::LESS.load(Relaxed) { "this PC gets no more" } else { "Windows allows no more" }) } else { String::new() }));
}
/// RAM in whole pages, to be page-locked.
pub fn big_host(n: usize) -> Result<*mut u8, String> {
    // Windows: MEM_COMMIT|MEM_RESERVE, PAGE_READWRITE. Linux: PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS.
    #[cfg(windows)] let p = unsafe { VirtualAlloc(std::ptr::null_mut(), n, 0x3000, 4) };
    #[cfg(not(windows))] let p = unsafe { mmap(std::ptr::null_mut(), n, 3, 0x22, -1, 0) };
    if p.is_null() || (!cfg!(windows) && p as isize == -1) { return Err(format!("not enough RAM for {:.1} GiB", n as f64 / (1u64 << 30) as f64)); }
    // Give the kernel the hint before HIP pins the expert mapping. Skip small
    // allocations, including the temporary page-lock reserve.
    #[cfg(target_os = "linux")]
    if n >= 2usize << 30 && std::env::var("PYROCLAST_HUGEPAGES").as_deref() == Ok("1") {
        extern "C" { fn madvise(addr: *mut u8, len: usize, advice: i32) -> i32; }
        const MADV_HUGEPAGE: i32 = 14;
        if unsafe { madvise(p, n, MADV_HUGEPAGE) } != 0 {
            crate::logging::warn(format!("huge page request failed, continuing with normal pages: {}", std::io::Error::last_os_error()));
        }
    }
    Ok(p)
}
/// Registers all `bytes` as one mapped block, if the page-lock limit allows it. One block keeps the GPU view contiguous.
pub fn lock_whole(p: *mut u8, bytes: usize, spare: usize) -> Option<Ptr> {
    if let Ok(v) = std::env::var("PYROCLAST_LOCK") {
        if v.parse::<f64>().map_or(true, |g| ((g * (1u64 << 30) as f64) as usize) < bytes) { return None; }
    } else if pins::allow(1, bytes) == 0 { return None; } // an earlier start failed with that much: `lock` takes what is left
    let hold = big_host(spare).ok()?;
    let held = hip::host_register(hold, spare).is_ok();
    let out = if held { hip::host_register(p, bytes).ok() } else { None };
    if held { hip::host_unregister(hold); }
    free_host(hold, spare);
    if out.is_some() { pins::LOCKED.fetch_add(bytes, Relaxed); pins::pretend(); }
    out
}
/// Page-locks `parts` pieces of `each` bytes from `p` on, as long as Windows allows it and would allow `spare` bytes more.
/// Returns how many it got.
pub fn lock(p: *mut u8, parts: usize, each: usize, spare: usize) -> usize {
    assert!(each % 4096 == 0);
    let Ok(hold) = big_host(spare) else { return 0 };
    let held = hip::host_register(hold, spare).is_ok();
    // PYROCLAST_LOCK: GiB at most, for PCs whose driver does not cope with more, and to try what a PC with less RAM does
    let parts = match std::env::var("PYROCLAST_LOCK").ok().and_then(|v| v.parse::<f64>().ok()) { Some(g) => parts.min((g * (1u64 << 30) as f64) as usize / each), None => pins::allow(parts, each) };
    let n = if held { (0..parts).take_while(|i| hip::host_register(unsafe { p.add(i * each) }, each).is_ok()).count() } else { 0 };
    if held { hip::host_unregister(hold); }
    free_host(hold, spare);
    let n = settled(n, each, |i| hip::host_unregister(unsafe { p.add(i * each) }), crate::win::free_commit, std::time::Duration::from_secs(4));
    pins::LOCKED.fetch_add(n * each, Relaxed);
    pins::pretend();
    n
}
/// Windows counts page-locked RAM twice in what it can promise to all programs, and makes the page file larger for it. With little room on the
/// drive nothing is left after a large model, and the driver gives up at its next request (error 719). So this waits until some is left again,
/// and if that does not come, releases pieces from the end, 4 GiB at most: that is enough where it helps, and everything unlocked is read more slowly.
/// `n` pieces are locked; returns how many stay.
fn settled(mut n: usize, each: usize, release: impl Fn(usize), left: impl Fn() -> Option<usize>, patience: std::time::Duration) -> usize {
    const LEAST: usize = 1 << 30; // the loader's threads take less; Windows makes the page file larger only when it must, so more hardly ever comes
    let before = n;
    let mut until = std::time::Instant::now() + patience;
    while n > 0 && (before - n) * each < 4 << 30 && left().is_some_and(|l| l < LEAST) {
        if std::time::Instant::now() < until { std::thread::sleep(patience / 80); continue; }
        for _ in 0..((1 << 30) / each).clamp(1, n) { n -= 1; release(n); }
        until = std::time::Instant::now() + patience / 20;
    }
    if n < before { crate::logging::warn(format!("Windows is short of memory for all programs together: {:.1} GiB less is page-locked. A larger page file or more room on its drive helps", ((before - n) * each) as f64 / (1u64 << 30) as f64)); }
    n
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    #[test] fn locked_ram_leaves_windows_room() {
        const G: usize = 1 << 30;
        let run = |n: usize, start: usize, grows: usize| {
            let (left, gone) = (Cell::new(start), Cell::new(0));
            let r = settled(n, G / 4, |_| { left.set(left.get() + G / 4); gone.set(gone.get() + 1); }, || { left.set(left.get() + grows); Some(left.get()) }, std::time::Duration::from_millis(80));
            assert_eq!(r + gone.get(), n);
            r
        };
        assert_eq!(run(100, 5 * G, 0), 100);      // enough from the start
        assert_eq!(run(100, 0, G / 4), 100);      // the page file grows meanwhile
        assert_eq!(run(100, G / 2, 0), 96);       // it does not: 1 GiB goes
        assert_eq!(settled(100, G / 4, |_| {}, || Some(0), std::time::Duration::ZERO), 84); // nothing helps: 4 GiB, not all
        assert_eq!(run(2, 0, 0), 0);              // nothing more to give
        assert_eq!(settled(7, G, |_| unreachable!(), || None, std::time::Duration::ZERO), 7); // Linux
    }
}
