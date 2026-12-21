// Memory for weights: VRAM in big blocks, RAM in one piece, page-locked as far as Windows allows it.
use crate::hip::{self, Ptr};

/// Bump allocator over 64 MiB VRAM blocks.
pub struct Vram { cur: Ptr, left: usize, pub total: usize }
impl Vram {
    pub fn new() -> Vram { Vram { cur: 0, left: 0, total: 0 } }
    pub fn get(&mut self, n: usize) -> Ptr {
        let n = n.next_multiple_of(256);
        if n >= 8 << 20 { self.total += n; return hip::malloc(n); }
        if n > self.left { self.cur = hip::malloc(64 << 20); self.left = 64 << 20; self.total += 64 << 20; }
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
pub const ENGINE_PINS: usize = 1 << 30; // more than the loader's and the engine's own page-locked buffers take
/// Windows limits how much RAM one program may page-lock: 76 GiB on a PC with 96, about 46.5 on one with 64. So what the GPU reads
/// directly comes first, then the experts: they are only ever copied. If not all fit, the draft head's stay behind, which reading a
/// prompt never needs.
pub fn gpu_host(n: usize) -> Result<(*mut u8, Ptr), String> {
    let p = big_host(n)?;
    Ok((p, hip::host_register(p, n).map_err(|e| format!("page-locking RAM: {e}"))?))
}
/// Says how it went: `n` bytes are page-locked, `left` experts are not.
pub fn told(n: usize, left: usize, t: std::time::Instant) {
    eprintln!("  page-locked {:.1} GiB of RAM in {:.1} s{}", n as f64 / (1u64 << 30) as f64, t.elapsed().as_secs_f32(),
        if left > 0 { format!("; Windows allows no more, {left} experts take a detour") } else { String::new() });
}
/// RAM in whole pages, to be page-locked.
pub fn big_host(n: usize) -> Result<*mut u8, String> {
    // Windows: MEM_COMMIT|MEM_RESERVE, PAGE_READWRITE. Linux: PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS.
    #[cfg(windows)] let p = unsafe { VirtualAlloc(std::ptr::null_mut(), n, 0x3000, 4) };
    #[cfg(not(windows))] let p = unsafe { mmap(std::ptr::null_mut(), n, 3, 0x22, -1, 0) };
    if p.is_null() || (!cfg!(windows) && p as isize == -1) { return Err(format!("not enough RAM for {:.1} GiB", n as f64 / (1u64 << 30) as f64)); }
    Ok(p)
}
/// Page-locks `parts` pieces of `each` bytes from `p` on, as long as Windows allows it and would allow `spare` bytes more.
/// Returns how many it got.
pub fn lock(p: *mut u8, parts: usize, each: usize, spare: usize) -> usize {
    assert!(each % 4096 == 0);
    let Ok(hold) = big_host(spare) else { return 0 };
    let held = hip::host_register(hold, spare).is_ok();
    let n = if held { (0..parts).take_while(|i| hip::host_register(unsafe { p.add(i * each) }, each).is_ok()).count() } else { 0 };
    if held { hip::host_unregister(hold); }
    free_host(hold, spare);
    n
}

/// RAM that programs can still have without anything being swapped out, in bytes.
#[cfg(not(windows))]
pub fn available() -> usize {
    let text = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let kb = |key: &str| text.lines().find_map(|l| l.strip_prefix(key)?.trim().strip_suffix("kB")?.trim().parse::<usize>().ok());
    kb("MemAvailable:").or(kb("MemFree:")).unwrap_or(0) << 10
}
#[cfg(windows)]
pub fn available() -> usize {
    #[repr(C)] struct Status { len: u32, load: u32, total: u64, avail: u64, rest: [u64; 5] }
    #[link(name = "kernel32")] extern "system" { fn GlobalMemoryStatusEx(s: *mut Status) -> i32; }
    let mut s = Status { len: 64, load: 0, total: 0, avail: 0, rest: [0; 5] };
    if unsafe { GlobalMemoryStatusEx(&mut s) } == 0 { 0 } else { s.avail as usize }
}
