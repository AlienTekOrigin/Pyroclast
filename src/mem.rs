// Memory for weights: VRAM in big blocks, page-locked RAM in one piece.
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

#[link(name = "kernel32")]
extern "system" { fn VirtualAlloc(p: *mut u8, n: usize, kind: u32, prot: u32) -> *mut u8; }
/// Page-locked host memory in one piece for the CPU; the GPU sees each of the `parts` at its own address.
pub fn big_host(parts: usize, each: usize) -> Result<(*mut u8, Vec<Ptr>), String> {
    assert!(each % 4096 == 0);
    let n = parts * each;
    let p = unsafe { VirtualAlloc(std::ptr::null_mut(), n, 0x3000, 4) };
    if p.is_null() { return Err(format!("not enough RAM for {:.1} GiB", n as f64 / (1u64 << 30) as f64)); }
    let dev = (0..parts).map(|i| hip::host_register(unsafe { p.add(i * each) }, each).map_err(|e| format!("page-locking RAM: {e}"))).collect::<Result<_, _>>()?;
    Ok((p, dev))
}
