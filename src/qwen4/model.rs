// Loading Qwen4 35B-A3B (and Qwen3.8-Flash-Next, see sizes.rs): dense weights to VRAM, all 10240 experts and the n-gram table to page-locked RAM.
// Files with NVFP4 experts (made for the Ember engine) have them as in nv.rs, the n-gram table in FP8, and some dense weights apart or as bf16.
// Files with mixed experts (4 to 8 bits, another in every block) have a part of them apart, see kq.rs, and their words in 8 bits.
// Files that fit none of these, finetunes and dynamic files in the common formats, have every matrix as it is in the file, see any.rs (`Sort::Any`).
// Files with experts in i-quants (GSQ-RCO) have them as in iq.rs, their large projections in K formats or IQ4_XS (kq.rs), their words as bf16.
use super::experts::{self, pair_row, place, M, S1, W1, W2};
use super::kq::Sort;
use super::{any, iq, kq, maths, nv};
use crate::gguf::{self, f16_to_f32, Aligned, Gguf, Tensor};
use crate::hip::{self, Ptr, Stream};
use crate::mem::{self, gpu_host};
use crate::rows::{Place, Rows};
use crate::store::{Sizes, Store};
pub use crate::mem::Vram;
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::sync::Mutex;

pub use super::sizes::{AH, ATTN, BLOCKS, EXPERTS, H, HG, HV, JOIN, KX, LOW, NEXT, PLE_SIZE, PLE_W};
use super::sizes::{NAME, PLE_FROM, PLE_KERNEL_ROWS};
pub const WIDE: usize = 4 * H; // the four residual streams
pub const VOCAB: usize = 248320;
pub const MOE: usize = BLOCKS;
pub const GCONV: usize = (2 * 16 + HV) * 128; // a linear attention's queries, keys and values
pub const GDIM: usize = GCONV + HV * 128 + 2 * HV; // its projection: those, then gate, beta and alpha
pub const ADIM: usize = AH * 512 + 2 * 512 + 512 + 128; // an attention's: queries with their gates, keys, values, the indexer's
/// The 16 rows of the n-gram table for a token, `t[0]`, and the two before it, as `ple_row` in kernels/qwen4.cpp finds them.
pub fn rows_of(t: [u32; 3]) -> [u32; 16] {
    const EOT: u32 = 248044;
    let t2 = if t[1] != EOT { t[2] } else { EOT };
    let two = (t[0] as u64).wrapping_mul(23703573157769) ^ (t[1] as u64).wrapping_mul(20109073645365);
    let three = two ^ (t2 as u64).wrapping_mul(8052911324071);
    std::array::from_fn(|g| (if g < 8 { two } else { three } % PLE_SIZE[g] as u64) as u32 + PLE_FROM[g])
}
/// What stands before the first token.
pub const NOTHING: u32 = 248044;

/// A matrix in VRAM. Q8: int8 [n][k], then one f16 scale per 32 columns. Else f16 [n][k], to be multiplied by `scale`.
/// k6: the output head of a 4-bit file, see kq.rs. kq: the type of a matrix that lies the same way, 0 if it is none.
#[derive(Clone, Copy, Default)]
pub struct Mat { pub w: Ptr, pub s: Ptr, pub k: usize, pub n: usize, pub scale: f32, pub k6: bool, pub kq: u32 }
impl Mat {
    pub fn q8(&self) -> bool { self.s != 0 }
    /// f16, to be multiplied by `scale`.
    pub fn half(&self) -> bool { self.w != 0 && !self.q8() && !self.k6 && self.kq == 0 }
    pub fn bytes(&self) -> usize { if self.k6 { kq::size(gguf::Q6_K, self.n * self.k) } else if self.kq != 0 { any::size(self.kq, self.n * self.k) } else if self.q8() { self.n * self.k / 32 * 34 } else { self.n * self.k * 2 } }
    /// What the kernels call the format of such a matrix: the bits of a K format, 0 for IQ4_XS, 64 + its number in GGUF files for any other.
    pub fn fmt(&self) -> i32 { match self.kq { gguf::Q4_K => 4, gguf::Q5_K => 5, gguf::Q6_K => 6, 0 | gguf::IQ4_XS => 0, t => 64 + t as i32 } }
}
/// What turns the four streams into one vector: norm weights [WIDE], the rows that set how much of the result goes back into each
/// stream (f32 [4][WIDE]), a squeeze to LOW numbers, and the gates made from them [WIDE][LOW].
#[derive(Clone, Copy, Default)]
pub struct Mix { pub norm: Ptr, pub inject: Ptr, pub down: Mat, pub up: Mat }
#[derive(Clone, Copy, Default)]
pub struct Gdn { pub proj: Mat, /// beta and alpha, if they are not the last rows of `proj`
    pub ba: Mat, /// `Sort::Any`: rows that follow those of `ba`, a matrix for each format
    pub rest: [Mat; 2], pub out: Mat, pub conv: Ptr, pub a: Ptr, pub dt: Ptr, pub norm: Ptr }
#[derive(Clone, Copy, Default)]
pub struct Attn { pub layer: usize, pub proj: Mat, /// the indexer's rows, if they are not the last ones of `proj`
    pub idx: Mat, /// as in Gdn
    pub rest: [Mat; 3], pub out: Mat, pub nq: Ptr, pub nk: Ptr, pub niq: Ptr, pub nik: Ptr }
pub enum Mixer { Gdn(Gdn), Attn(Attn) }
#[derive(Clone, Copy, Default)]
pub struct Moe { pub router: Mat, pub gate: Ptr, pub s1: Mat, pub s2: Mat, /// what the kernels call the kind of its experts
    pub kind: i32 }
pub struct Block { pub amix: Mix, pub mixer: Mixer, pub fmix: Mix, pub moe: Moe }
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PleKind { #[default] Native, Q8, Bf16 }
#[derive(Clone, Copy, Default)]
pub struct Ple { pub kv: Mat, /// the value's rows, if they are not the last ones of `kv`
    pub rest: Mat, pub nk: Ptr, pub nq: Ptr, pub nc: Ptr, pub conv: Ptr, /// the n-gram table, as the GPU addresses it; 0 if it stays on the SSD
    pub table: Ptr, /// what an FP8 table's values are multiplied by; `Sort::Any`: the bits are the number of the table's format
    pub scale: f32, pub kind: PleKind }

/// A pre-repacked copy of the experts that stay on the SSD, in the layout of their places in RAM: a fetch is then a read, not a
/// conversion (repacking Q4_K/Q5_1 into a slot costs a thread some 0.5 ms per expert).
pub struct Sidecar { pub offs: Vec<std::sync::atomic::AtomicU64>, // offs[e]: 0, or file offset + 1; 0 again after a read of it failed
    /// Reads are positional on both systems: `read_at` and `seek_read` do not move the file position. On Windows each reader
    /// still takes a handle of its own, so concurrent reads never share a file object.
    #[cfg(not(windows))] file: std::fs::File, #[cfg(windows)] path: std::path::PathBuf, #[cfg(windows)] handles: Mutex<Vec<std::fs::File>> }
impl Sidecar {
    fn new(_path: &std::path::Path, offs: Vec<u64>, file: std::fs::File) -> Sidecar {
        let offs = offs.into_iter().map(std::sync::atomic::AtomicU64::new).collect();
        #[cfg(not(windows))] { Sidecar { offs, file } }
        #[cfg(windows)] { Sidecar { offs, path: _path.to_path_buf(), handles: Mutex::new(vec![file]) } }
    }
    /// Reads at `off` into `buf`, from any thread at once.
    fn read(&self, buf: &mut [u8], off: u64) -> std::io::Result<usize> {
        #[cfg(not(windows))]
        { read_at(&self.file, buf, off) }
        #[cfg(windows)]
        {
            let f = match self.handles.lock().unwrap().pop() { Some(f) => f, None => open_sidecar(&self.path)? };
            let r = read_at(&f, buf, off);
            self.handles.lock().unwrap().push(f);
            r
        }
    }
}
/// Reads at `off`; `read_at` and `seek_read` are positional and do not move the file's position.
fn read_at(f: &std::fs::File, buf: &mut [u8], off: u64) -> std::io::Result<usize> {
    #[cfg(not(windows))] { use std::os::unix::fs::FileExt; f.read_at(buf, off) }
    #[cfg(windows)] { use std::os::windows::fs::FileExt; f.seek_read(buf, off) }
}
/// Writes at `off`; `write_at` and `seek_write` are positional and do not move the file's position.
fn write_at(f: &std::fs::File, buf: &[u8], off: u64) -> std::io::Result<usize> {
    #[cfg(not(windows))] { use std::os::unix::fs::FileExt; f.write_at(buf, off) }
    #[cfg(windows)] { use std::os::windows::fs::FileExt; f.seek_write(buf, off) }
}
/// Opens the cache for writing, unbuffered where the system has such a flag (`O_DIRECT`, `FILE_FLAG_NO_BUFFERING`).
fn open_cache(p: &std::path::Path) -> std::io::Result<std::fs::File> {
    let plain = || std::fs::OpenOptions::new().read(true).write(true).create(true).open(p);
    #[cfg(not(windows))]
    { use std::os::unix::fs::OpenOptionsExt; std::fs::OpenOptions::new().read(true).write(true).create(true).custom_flags(0x4000).open(p).or_else(|_| plain()) }
    #[cfg(windows)]
    { use std::os::windows::fs::OpenOptionsExt; std::fs::OpenOptions::new().read(true).write(true).create(true).custom_flags(0x2000_0000).open(p).or_else(|_| plain()) }
}
/// Opens the cache for reading, buffered if the system refuses the unbuffered flag (`open_raw` has no such fallback on Windows).
fn open_sidecar(p: &std::path::Path) -> std::io::Result<std::fs::File> {
    crate::gguf::open_raw(p).or_else(|_| std::fs::File::open(p))
}
/// Bump this whenever the index layout changes: an older index is then ignored and the cache rebuilt in place.
const CACHE_MAGIC: &[u8; 8] = b"PRQ4RPK3";
/// Bump this whenever a repacked expert's bytes change what they mean or their order while keeping their size, kind and
/// model files: the key of every cache folder carries it, so the cache of an older layout is ignored rather than read as
/// the new one. (A change to a kind's size or to the kinds of a file already changes the key through those fields.)
const BLOB_LAYOUT: u64 = 1;
/// Which bytes of a page-rounded blob of `padded` bytes part `which` of `total` holds: what one fetch reads.
fn part_span(padded: usize, which: usize, total: usize) -> (usize, usize) {
    let pages = padded / 4096;
    let (a, b) = (which * pages / total, (which + 1) * pages / total);
    (a * 4096, (b - a) * 4096)
}
/// Reads part `which` of expert `id`'s entry, which lies at `o` (file offset + 1), into `dst`: true if all its bytes came.
/// A short read or a read error drops the whole entry for the rest of the run (the fetch then repacks it from the model file).
fn read_sidecar_part(sc: &Sidecar, id: usize, o: u64, blob: usize, total: usize, which: usize, dst: &mut [u8]) -> bool {
    if o == 0 || which >= total { return false; }
    let (bo, n) = part_span(blob, which, total);
    if n > dst.len() { return false; }
    let dst = &mut dst[..n];
    let mut got = 0;
    // Positional reads of whole pages (O_DIRECT, FILE_FLAG_NO_BUFFERING): a short read leaves `got` off a page boundary, so
    // the next read would fail; that too ends in a dropped entry and a fetch from the model file, which is safe.
    while got < n {
        match sc.read(&mut dst[got..], (o - 1) + (bo + got) as u64) {
            Ok(0) | Err(_) => {
                if sc.offs.get(id).is_some_and(|x| x.swap(0, Relaxed) != 0) {
                    eprintln!("  repack cache: expert {id} part {which} cannot be read; fetching it from the model file");
                }
                return false;
            }
            Ok(r) => got += r,
        }
    }
    true
}
/// Reads the cache's index of version `CACHE_MAGIC`; leaves `offs` zero if absent or of another version.
fn read_cache_index(ipath: &std::path::Path, n: usize, offs: &mut [u64]) {
    offs.fill(0);
    let Ok(ix) = std::fs::read(ipath) else { return };
    if ix.len() != 16 + n * 8 || &ix[..8] != CACHE_MAGIC || u64::from_le_bytes(ix[8..16].try_into().unwrap()) != n as u64 { return; }
    for i in 0..n {
        let at = 16 + i * 8;
        offs[i] = u64::from_le_bytes(ix[at..at + 8].try_into().unwrap());
    }
}
/// Drops entries that are not page-aligned or run past `data_len`; returns the end of the last valid one.
/// `blob(e)`: bytes of expert `e`'s copy.
fn validate_cache(blob: impl Fn(usize) -> u64, offs: &mut [u64], data_len: u64) -> u64 {
    let mut max_end = 0u64;
    for e in 0..offs.len() {
        let o = offs[e];
        if o == 0 { continue; }
        let at = o - 1;
        let b = blob(e);
        if at % 4096 != 0 || at.saturating_add(b) > data_len { offs[e] = 0; } else { max_end = max_end.max(at + b); }
    }
    max_end
}
/// Publishes the index atomically. The data it names must already be synced: the tmp file is synced before the rename, and
/// on Unix the folder too afterwards (best effort), so neither a crash nor another process sees a half-written index.
fn save_index(ipath: &std::path::Path, offs: &[u64]) -> std::io::Result<()> {
    use std::io::Write;
    let mut ix = Vec::with_capacity(16 + offs.len() * 8);
    ix.extend_from_slice(CACHE_MAGIC);
    ix.extend_from_slice(&(offs.len() as u64).to_le_bytes());
    for o in offs { ix.extend_from_slice(&o.to_le_bytes()); }
    let tmp = ipath.with_extension("tmp");
    let mut f = std::fs::File::create(&tmp)?;
    f.write_all(&ix)?;
    f.sync_all()?;
    drop(f);
    std::fs::rename(&tmp, ipath)?;
    #[cfg(not(windows))]
    { let _ = std::fs::File::open(ipath.parent().unwrap_or(std::path::Path::new("."))).and_then(|d| d.sync_all()); }
    Ok(())
}
/// The experts of `missing` whose blobs fit in `budget` bytes, in order; stops at the first that does not fit.
fn plan_todo(missing: &[usize], blob: impl Fn(usize) -> u64, mut budget: u64) -> Vec<usize> {
    let mut todo = Vec::with_capacity(missing.len());
    for &e in missing {
        let b = blob(e);
        if b > budget { break; }
        budget -= b;
        todo.push(e);
    }
    todo
}
/// The bytes the cache key holds for a model file's path: absolute, with symlinks resolved, and lower case on Windows,
/// where `D:\Models` and `d:\models` name one file. Every field of the key is fed with its length in front, so no two
/// different paths or lists of paths read the same.
fn key_path(p: &std::path::Path) -> Vec<u8> {
    let c = std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    #[cfg(windows)]
    { c.to_string_lossy().to_lowercase().into_bytes() }
    #[cfg(not(windows))]
    { use std::os::unix::ffi::OsStrExt; c.as_os_str().as_bytes().to_vec() }
}
/// Feeds `feed` with one page of `f` at `off`, framed by where it lies and how many bytes came, so that a short read or
/// an absent page reads differently from zeros.
fn feed_page(feed: &mut impl FnMut(&[u8]), f: &std::fs::File, off: u64, buf: &mut [u8]) {
    let mut got = 0;
    while got < buf.len() {
        match read_at(f, &mut buf[got..], off + got as u64) {
            Ok(0) | Err(_) => break,
            Ok(r) => got += r,
        }
    }
    feed(&off.to_le_bytes());
    feed(&(got as u64).to_le_bytes());
    feed(&buf[..got]);
}
/// Feeds the cache key with what tells one model file's bytes from another's without reading all of it: the path, its
/// length, its modification time, and its first, last and 16 pages spread over it. A file replaced in place with the same
/// length, and even with the same modification time (a copy that keeps it, another finetune of one size), still lands on
/// pages that differ, and gets a cache of its own rather than stale experts.
fn feed_model(feed: &mut impl FnMut(&[u8]), p: &std::path::Path) {
    const SAMPLE: usize = 16; // pages spread over the file, besides its first and last
    let key = key_path(p);
    feed(&(key.len() as u64).to_le_bytes());
    feed(&key);
    let m = std::fs::metadata(p).ok();
    feed(&m.as_ref().map_or(0, |m| m.len()).to_le_bytes());
    let (secs, nanos) = m.as_ref().and_then(|m| m.modified().ok()).and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or((0, 0), |d| (d.as_secs(), d.subsec_nanos()));
    feed(&secs.to_le_bytes());
    feed(&nanos.to_le_bytes());
    let Ok(f) = std::fs::File::open(p) else { feed(&0u64.to_le_bytes()); return };
    let len = f.metadata().map_or(0, |m| m.len());
    let mut buf = [0u8; 4096];
    feed_page(feed, &f, 0, &mut buf);
    if len > 4096 { feed_page(feed, &f, len - 4096, &mut buf); } else { feed(&0u64.to_le_bytes()); feed(&0u64.to_le_bytes()); }
    let pages = len / 4096;
    let mut last = u64::MAX;
    for i in 1..=SAMPLE {
        let off = (pages as u128 * i as u128 / (SAMPLE + 1) as u128) as u64 * 4096;
        // only pages the two ends do not already cover, each read once
        if off == 0 || off + 4096 > len.saturating_sub(4096) || off == last { continue; }
        last = off;
        feed_page(feed, &f, off, &mut buf);
    }
}
/// The hash that names a model's cache folder: the model files, how many experts there are and how a blob is split into
/// parts, the blob layout, and each kind of expert with the bytes its copy takes. A build that changes a kind's size or
/// the layout therefore gets a cache of its own instead of reading the bytes of the old one as the new one.
fn sidecar_key(paths: &[std::path::PathBuf], kinds: &[u16], total: usize, layout: u64, blob: impl Fn(usize) -> u64) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut feed = |b: &[u8]| for &x in b { h ^= x as u64; h = h.wrapping_mul(0x100000001b3); };
    feed(&layout.to_le_bytes());
    for p in paths { feed_model(&mut feed, p); }
    feed(&((MOE * EXPERTS) as u64).to_le_bytes());
    // how a blob is split into fetch parts is part of the key too
    feed(&(total as u64).to_le_bytes());
    // only the model's kinds: the draft head's experts are never cached, and hashing its kind would build a second cache
    // for the same model file whenever the draft head is switched on or off
    for &k in &kinds[..MOE.min(kinds.len())] { feed(&k.to_le_bytes()); feed(&blob(k as usize).to_le_bytes()); }
    h
}
/// An exclusive lock for the mutable part of a cache folder, released when dropped (or if the process ends).
struct CacheLock(std::fs::File);
#[cfg(not(windows))]
fn lock_file(f: &std::fs::File, wait: bool) -> std::io::Result<()> {
    extern "C" { fn flock(fd: i32, op: i32) -> i32; }
    use std::os::unix::io::AsRawFd;
    let op = 2 | if wait { 0 } else { 4 }; // LOCK_EX, LOCK_NB
    if unsafe { flock(f.as_raw_fd(), op) } == 0 { Ok(()) } else { Err(std::io::Error::last_os_error()) }
}
#[cfg(windows)]
#[repr(C)]
#[allow(dead_code)]
struct Overlapped { internal: usize, internal_high: usize, offset: u32, offset_high: u32, event: *mut std::ffi::c_void }
#[cfg(windows)]
fn lock_file(f: &std::fs::File, wait: bool) -> std::io::Result<()> {
    #[link(name = "kernel32")]
    extern "system" { fn LockFileEx(h: *mut std::ffi::c_void, flags: u32, reserved: u32, low: u32, high: u32, ov: *mut Overlapped) -> i32; }
    use std::os::windows::io::AsRawHandle;
    let mut ov = Overlapped { internal: 0, internal_high: 0, offset: 0, offset_high: 0, event: std::ptr::null_mut() };
    let flags = 2 | if wait { 0 } else { 1 }; // LOCKFILE_EXCLUSIVE_LOCK, LOCKFILE_FAIL_IMMEDIATELY
    if unsafe { LockFileEx(f.as_raw_handle(), flags, 0, 1, 0, &mut ov) } != 0 { Ok(()) } else { Err(std::io::Error::last_os_error()) }
}
impl Drop for CacheLock {
    fn drop(&mut self) {
        #[cfg(not(windows))]
        { use std::os::unix::io::AsRawFd; extern "C" { fn flock(fd: i32, op: i32) -> i32; } unsafe { flock(self.0.as_raw_fd(), 8); } }
        #[cfg(windows)]
        {
            #[link(name = "kernel32")]
            extern "system" { fn UnlockFileEx(h: *mut std::ffi::c_void, reserved: u32, low: u32, high: u32, ov: *mut Overlapped) -> i32; }
            use std::os::windows::io::AsRawHandle;
            let mut ov = Overlapped { internal: 0, internal_high: 0, offset: 0, offset_high: 0, event: std::ptr::null_mut() };
            unsafe { UnlockFileEx(self.0.as_raw_handle(), 0, 1, 0, &mut ov); }
        }
    }
}
/// Takes the cache folder's exclusive lock; says so and waits if another process is repacking it.
fn acquire_cache_lock(dir: &std::path::Path) -> std::io::Result<CacheLock> {
    let f = std::fs::OpenOptions::new().read(true).write(true).create(true).open(dir.join("lock"))?;
    if let Err(e) = lock_file(&f, false) {
        let busy = e.kind() == std::io::ErrorKind::WouldBlock || matches!(e.raw_os_error(), Some(11 | 33 | 35));
        if !busy { return Err(e); }
        eprintln!("  repack cache: another Pyroclast is repacking {}; waiting", dir.display());
        lock_file(&f, true)?;
    }
    Ok(CacheLock(f))
}
fn free_bytes(p: &std::path::Path) -> Option<u64> { crate::gguf::disk_space(p).map(|(free, _)| free) }
pub struct Model {
    pub blocks: Vec<Block>,
    pub ple: Ple,
    pub head_mix: Mix,
    pub head: Mat,
    pub rot: Ptr,             // rotations by 0..1023 positions, then by 0..1023 times 1024, 32 pairs of cos and sin each
    pub store: Store,         // the experts in RAM, by block * EXPERTS + e
    classes: (Vec<u8>, Sizes), // Flash-Next and `Sort::Any`: the layers' experts differ in size
    names: Vec<String>,       // of the experts' tensors, by block and part: for those that stay on the SSD
    pub source: Option<Gguf>, // the model file, if there are any
    later: [Vec<Job>; 2],     // what loads them, for the model and for the draft head
    pub host: usize,          // bytes of RAM the rest takes
    pub four: bool,           // a 3- or 4-bit file: experts as in kq.rs, shared experts and most dense weights 8 bits, tables 4
    s: Stream,                // the one the weights were loaded with. A stream more or less changes which of them share a hardware queue: with one more, prompts were read 11% slower
    pub sort: Sort,           // which sort of a 3- or 4-bit file: slots and kernels of its own
    pub nv: bool,             // experts in NVFP4 as in nv.rs, shared experts 8 bits, the n-gram table FP8
    pub iq: bool,             // experts in i-quants as in iq.rs, shared experts 8 bits, the words bf16, the n-gram table 4 bits or bf16
    pub kinds: Vec<u16>,      // of the experts, by block: index into kq::KINDS, or iq::kind, or any::kind; 0 in an 8-bit file
    pub embed_dev: Ptr,       // page-locked rows as in the file, 64 blocks each, as the GPU addresses them; `Sort::Any`: see any_word in kernels/any.h
    pub eps: f32,
    pub ctx: usize,
    pub vram: usize,
    pub draft: Option<Draft>,
    pub rows: Option<Rows>,   // the n-gram table, if it stays on the SSD
    pub sidecar: Option<Sidecar>, // repacked copies of the SSD experts, if there is a cache file
}
/// The draft head ("MTP"): one more attention + MoE block that guesses the next token from the model's four residual streams.
pub struct Draft { pub ne: Ptr, pub nh: Ptr, pub join: Mat, pub amix: Mix, pub attn: Attn, pub fmix: Mix, pub moe: Moe, pub head_mix: Mix }
unsafe impl Send for Model {}
unsafe impl Sync for Model {}
impl Model {
    pub fn code(&self) -> &'static [u8] { code(self.four, self.sort, self.nv, self.iq) }
    pub fn mixed(&self) -> bool { self.four && self.sort == Sort::Mixed }
    /// Whether SSD experts are repacked into a sidecar cache: every Flash-Next file whose build carries the cache code
    /// (`NEXT`), not only 4-bit ones: `few()` fails for any other format and the `Sort::Any` fallback also sets `four`,
    /// so 3-bit, i-quant and other common formats are repacked too. `repack_matrix` reproduces their layouts.
    pub fn repacks(&self) -> bool { NEXT && self.four }
    /// See `Lists`: with mixed experts the kernels must know which expert a slot has.
    pub fn mark(&self) -> u32 { (self.mixed() as u32) << 16 }
    /// Whether the kernels count slots in pages, because the experts of the layers differ in size.
    pub fn paged(&self) -> bool { NEXT || self.sort == Sort::Any }
    /// Bytes per expert.
    pub fn slot(&self) -> usize { if self.sort == Sort::Any { self.classes.1.large() } else { slot(self.four, self.sort, self.nv, self.iq) } }
    pub fn places(&self) -> Sizes { self.classes.1.clone() }
    pub fn class(&self, id: usize) -> u8 { self.classes.0[id / EXPERTS] }
    /// Microseconds a thread pool needs for one expert from RAM, and for one token of one expert.
    pub fn cost(&self) -> (f64, f64) { if self.iq { iq::COST } else if self.nv { nv::COST } else if self.four { kq::COST } else { experts::COST } }
    /// Nobody has timed NVFP4 experts or experts in i-quants on that PC yet.
    /// How often each expert is used, if that is known before the first word.
    pub fn usual() -> Option<Vec<f32>> { super::sizes::USAGE.map(|u| u.iter().map(|&x| (x as f32 / 255.0).powi(2)).collect()) }
    pub fn timed(&self) -> Option<(f64, f64)> { if self.nv || self.iq { None } else if self.four { Some(kq::TIMED) } else { Some(experts::TIMED) } }
    /// Bytes of expert `id`, at most a slot.
    pub fn size(&self, id: usize) -> usize { if self.sort == Sort::Any { any::used(self.kinds[id / EXPERTS] as usize) } else if self.four { kq::used(self.kinds[id / EXPERTS] as usize) } else { self.slot() } }
    /// Bytes an expert of `kind` takes in its slot: `any.rs` for files of mixed formats, `kq.rs` otherwise.
    fn expert_bytes(&self, kind: usize) -> usize { if self.sort == Sort::Any { any::used(kind) } else { kq::used(kind) } }
    /// Bytes of such an expert's copy in the sidecar: its slot's bytes, rounded up to a page.
    fn blob_bytes(&self, kind: usize) -> usize { self.expert_bytes(kind).next_multiple_of(4096) }
    pub fn expert(&self, id: usize) -> *const u8 { self.store.at(id) }
    /// In how many pieces the second matrices of a layer's experts are calculated while writing.
    pub fn pieces(&self, _: usize) -> usize { maths::PIECES }
    pub fn weights(&self, id: usize) -> maths::E { maths::E { p: self.expert(id), kind: if self.iq { maths::IQ + self.kinds[id / EXPERTS] as usize } else if self.nv { maths::NV } else if self.sort == Sort::Any { maths::ANY + self.kinds[id / EXPERTS] as usize } else if self.four { self.kinds[id / EXPERTS] as usize + 1 } else { 0 }, more: self.store.apart.get(id / EXPERTS).map_or(std::ptr::null(), |&(p, each)| p.wrapping_add(id % EXPERTS * each)) } }
    /// What the experts of a token read in block `b`: first and second matrix.
    pub fn experts_bytes(&self, b: usize) -> (usize, usize) {
        if self.iq { return (KX * iq::size(iq::N1), KX * iq::size(iq::N2)); }
        if self.nv { return (KX * nv::size(nv::N1), KX * nv::size(nv::N2)); }
        if self.sort == Sort::Any { let [g, u, d] = any::types(self.kinds[b] as usize); return (KX * (kq::size(g, any::N) + kq::size(u, any::N)), KX * kq::size(d, any::N)); }
        let (a, d) = if self.four { kq::KINDS[self.kinds[b] as usize] } else { return (KX * (W1 + S1), KX * (W2 + W2 / 16)) };
        (KX * kq::size(a, kq::N1), KX * if NEXT { kq::tight(d, kq::N2) } else { kq::size(d, kq::N2) })
    }
    pub fn moe_blocks(&self) -> Vec<usize> { (0..BLOCKS).collect() }
}

fn slot(four: bool, sort: Sort, nv: bool, iq: bool) -> usize { if iq { iq::SLOT } else if nv { nv::SLOT } else if four { sort.slot() } else { experts::SLOT } }
/// The kernels for a file.
pub fn code(four: bool, sort: Sort, nv: bool, iq: bool) -> &'static [u8] { let g = hip::gpu(); if iq { g.qwen4i() } else if nv { g.qwen4n() } else if four { sort.code() } else { g.qwen4() } }
fn is_k(t: &Tensor) -> bool { matches!(t.ty, gguf::Q4_K | gguf::Q5_K | gguf::Q6_K | gguf::IQ4_XS) }
/// Formats whose numbers can be read here, so that a draft head may have them: it is rounded to what the file's kernels know.
fn known(ty: u32) -> bool { any::takes(ty) || matches!(ty, gguf::BF16 | gguf::F16 | gguf::F32) }
fn is_float(ty: u32) -> bool { matches!(ty, gguf::BF16 | gguf::F16 | gguf::F32) }
/// The numbers of whole blocks of a tensor in a known format.
fn numbers(t: &Tensor, d: &[u8]) -> Vec<f32> {
    match t.ty {
        gguf::F32 => d.chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect(),
        gguf::F16 => d.chunks_exact(2).map(|x| f16_to_f32(u16::from_le_bytes([x[0], x[1]]))).collect(),
        gguf::BF16 => d.chunks_exact(2).map(|x| gguf::bf16_to_f32(u16::from_le_bytes([x[0], x[1]]))).collect(),
        ty => d.chunks_exact(t.bytes_of(256)).flat_map(|b| kq::values(ty, b)).collect(),
    }
}
/// The kind of expert closest to a draft head's with gate, up and down in these formats, among those that the file's kernels know.
fn nearest(sort: Sort, t: [u32; 3]) -> Option<usize> {
    let can = |ty: u32| matches!(ty, gguf::Q4_K | gguf::Q5_K | gguf::Q5_1); // kq::round
    if !t.iter().all(|&t| known(t)) { return None; }
    let same = |k: usize| { let (a, d) = kq::KINDS[k]; (a == t[0] && a == t[1], d == t[2]) };
    sort.kinds().filter(|&k| { let (a, d) = same(k); (a || can(kq::KINDS[k].0)) && (d || can(kq::KINDS[k].1)) }).max_by_key(|&k| { let (a, d) = same(k); a as u32 * 2 + d as u32 })
}
/// Which way the experts of a file with i-quants are read, see iq.rs. Those of another kind of file, which only a draft head may
/// have, are rounded into IQ3_S's codebook.
fn form(t: &Tensor) -> usize { iq::form(t.ty).unwrap_or(iq::FOUR) }
/// Accepted table types: the build's native one plus Q8_0 and BF16.
fn ple_ty_ok(ty: u32, four: bool, nv: bool) -> Result<PleKind, String> {
    let (native, name) = if nv { (gguf::F8, "F8") } else if four { (gguf::IQ4_NL, "IQ4_NL") } else { (gguf::Q8_0, "Q8_0") };
    if ty == native { return Ok(PleKind::Native); }
    if ty == gguf::Q8_0 { return Ok(PleKind::Q8); }
    if ty == gguf::BF16 { return Ok(PleKind::Bf16); }
    let mut allowed = vec![name];
    if native != gguf::Q8_0 { allowed.push("Q8_0"); }
    allowed.push("BF16");
    Err(format!("per_layer_token_embd.weight: type {ty} is not supported; allowed types: {}", allowed.join(", ")))
}
/// The rows in the file, provided they cover every row the kernels can address. Extra rows are ignored by the kernels.
fn ple_rows(t: &Tensor) -> Result<usize, String> {
    if t.dims.len() != 2 || t.dims[0] != PLE_W || t.dims[1] < PLE_KERNEL_ROWS {
        return Err(format!("per_layer_token_embd.weight: expected {} x at least {PLE_KERNEL_ROWS}, found {:?}", PLE_W, t.dims));
    }
    Ok(t.dims[1])
}
/// Values of a tensor in a K format as Q8_0 blocks: rounds, so only for the draft head, whose guesses are all checked. Q4_0 fits exactly.
fn as_q8(t: &Tensor, d: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(d.len() * 2);
    if t.ty == gguf::Q4_0 {
        for b in d.chunks_exact(18) { out.extend(&b[..2]); out.extend((0..32).map(|i| (b[2 + i % 16] >> (i / 16 * 4) & 15).wrapping_sub(8))); }
        return out;
    }
    for b in d.chunks_exact(t.bytes_of(256)) {
        for w in numbers(t, b).chunks_exact(32) {
            let s = gguf::f32_to_f16(w.iter().fold(0f32, |a, x| a.max(x.abs())) / 127.0);
            let up = f16_to_f32(s).recip();
            out.extend(s.to_le_bytes());
            out.extend(w.iter().map(|x| if s == 0 { 0 } else { (x * up).round().clamp(-127.0, 127.0) as i8 as u8 }));
        }
    }
    out
}

/// Where row `r` of a tensor goes in its matrix, so that rows the GPU needs together lie together (see kernels/qwen4.cpp).
#[derive(Clone, Copy)]
enum Order { Plain, Streams, Pair(usize) }
impl Order {
    fn at(self, r: usize) -> usize {
        match self { Order::Plain => r, Order::Streams => { let (s, h) = (r / H, r % H); (h >> 4) * 64 + s * 16 + (h & 15) } Order::Pair(up) => pair_row(up, r) }
    }
}
enum Job {
    /// rows of a Q8_0 tensor -> rows of a device matrix
    Q8 { name: String, from: usize, rows: usize, to: Mat, at: usize, order: Order },
    /// a shared expert's gate and up, Q8_0, laid out like a routed expert's
    Pair { gate: String, up: String, to: Mat },
    /// rows of the output head, Q6_K
    Head { name: &'static str, from: usize, rows: usize, to: Ptr },
    /// rows of a tensor in a format of kq.rs -> rows from `at` on of a device matrix of `n` rows that lies as there, in format `ty`
    Rows { name: String, from: usize, rows: usize, to: Ptr, n: usize, at: usize, ty: u32 },
    /// the words -> RAM, as a matrix that lies as in kq.rs
    Words { from: usize, rows: usize },
    /// bf16 tensors one under the other -> an f16 matrix; its factor goes into `scales[id]`
    Half { parts: Vec<(String, usize)>, order: Vec<Order>, to: Ptr, k: usize, id: usize, exact: bool },
    /// experts e0..e1 of one block; which = 0 gate, 1 up, 2 down
    Experts { name: String, b: usize, e0: usize, e1: usize, which: usize },
    /// bytes of a Q8_0 tensor as they are in the file, for tables in RAM
    Table { name: &'static str, from: usize, rows: usize, to: usize },
}

/// `exact`: refuse weights that f16 cannot hold. Only the draft head, whose guesses are all checked, may round.
struct Loader<'a> { g: &'a Gguf, jobs: Vec<Job>, v: Vram, s: Stream, halves: usize, exact: bool, four: bool, sort: Sort, nv: bool, iq: bool, kinds: Vec<u16> }
impl Loader<'_> {
    /// `dry`: only to find out whether the file fits, and what it needs: nothing is read, and the graphics card is not touched.
    fn new(g: &Gguf, exact: bool, (four, nv, iq): (bool, bool, bool), sort: Sort, dry: bool) -> Loader<'_> {
        Loader { g, jobs: vec![], v: if dry { Vram::counting() } else { Vram::new() }, s: if dry { Stream::nowhere() } else { Stream::new() }, halves: 0, exact, four, sort, nv, iq, kinds: vec![] }
    }
    fn dev<T>(&mut self, v: &[T]) -> Ptr {
        let n = std::mem::size_of_val(v);
        let p = self.v.get(n);
        if self.v.dry { return p; }
        self.s.copy_h2d(p, v.as_ptr() as _, n);
        self.s.sync();
        p
    }
    fn floats(&mut self, name: &str, n: usize) -> Result<Ptr, String> {
        let t = self.g.tensor(name)?;
        if !is_float(t.ty) { return Err(format!("{name}: expected floats, found type {}", t.ty)); }
        if self.v.dry && t.count() == n { return Ok(self.v.get(n * 4)); }
        let v = if self.v.dry { vec![0.0; t.count()] } else { self.g.floats(name)? };
        if v.len() != n { return Err(format!("{name}: expected {n} values, found {}", v.len())); }
        Ok(self.dev(&v))
    }
    /// Whether a tensor can go into a matrix of 8 bits.
    fn eight(&self, t: &Tensor) -> bool { t.ty == gguf::Q8_0 || !self.exact && known(t.ty) && !is_float(t.ty) }
    /// Whether it can be rounded to 8 bits if it has to be.
    fn rounds(&self, t: &Tensor) -> bool { self.eight(t) || !self.exact && known(t.ty) }
    /// Tensors one under the other, 8 bits if the file has them so, else f16; one alone in a K format or IQ4_XS stays as it is.
    fn dense(&mut self, parts: &[(String, usize)], k: usize) -> Result<Mat, String> {
        let t = self.g.tensor(&parts[0].0)?;
        if self.exact && parts.len() == 1 && is_k(t) { return self.rows(parts, k, t.ty); }
        if self.eight(t) { self.stack(parts, k) } else { self.half(&parts.iter().map(|p| (p.0.clone(), p.1, Order::Plain)).collect::<Vec<_>>(), k) }
    }
    /// Tensors one under the other in a format of kq.rs, nothing rounded but a draft head's to 8 bits.
    fn rows(&mut self, parts: &[(String, usize)], k: usize, ty: u32) -> Result<Mat, String> {
        let n: usize = parts.iter().map(|p| p.1).sum();
        let w = self.v.get(any::size(ty, n * k));
        self.rows_to(parts, k, ty, w)?;
        Ok(Mat { w, s: 0, k, n, scale: 1.0, k6: false, kq: ty })
    }
    fn rows_to(&mut self, parts: &[(String, usize)], k: usize, ty: u32, w: Ptr) -> Result<(), String> {
        let n: usize = parts.iter().map(|p| p.1).sum();
        let (mut at, step) = (0, (8 << 20) / k);
        for (name, rows) in parts {
            let t = self.g.tensor(name)?;
            if !(any::own(t.ty) == ty || ty == gguf::Q8_0 && self.rounds(t)) || t.dims != [k, *rows] || k % 256 != 0 && !is_float(ty) && (!any::short(ty) || k % 32 != 0 || *rows > step || k * rows % 256 != 0) || n % 4 != 0 { return Err(format!("{name}: expected type {ty}, {k} x {rows}, found type {} {:?}", t.ty, t.dims)); }
            for from in (0..*rows).step_by(step) { self.jobs.push(Job::Rows { name: name.clone(), from, rows: step.min(rows - from), to: w, n, at, ty }); }
            at += rows;
        }
        Ok(())
    }
    /// Tensors one under the other, each in its own format: neighbours that have the same are one matrix.
    fn several<const N: usize>(&mut self, parts: &[(String, usize)], k: usize) -> Result<[Mat; N], String> {
        let mut out = [Mat::default(); N];
        let types = parts.iter().map(|p| self.g.tensor(&p.0).map(|t| if is_float(t.ty) { gguf::F32 } else { any::own(t.ty) })).collect::<Result<Vec<_>, _>>()?;
        let (mut i, mut m) = (0, 0);
        while i < parts.len() {
            let j = (i..parts.len()).find(|&j| types[j] != types[i]).unwrap_or(parts.len());
            let run = &parts[i..j];
            out[m] = match types[i] {
                gguf::Q8_0 => self.stack(run, k)?,
                gguf::F32 => self.half(&run.iter().map(|p| (p.0.clone(), p.1, Order::Plain)).collect::<Vec<_>>(), k)?,
                ty if any::ALL.contains(&ty) => self.rows(run, k, ty)?,
                ty => return Err(format!("{}: type {ty} is not supported", run[0].0)),
            };
            (i, m) = (j, m + 1);
        }
        Ok(out)
    }
    fn q8(&mut self, name: &str, k: usize, n: usize, rows: usize, order: Order) -> Result<Mat, String> {
        let t = self.g.tensor(name)?;
        if !self.rounds(t) || t.dims != [k, n] { return Err(format!("{name}: expected Q8_0 {k} x {n}, found type {} {:?}", t.ty, t.dims)); }
        let w = self.v.get(rows * k / 32 * 34);
        let m = Mat { w, s: w + (rows * k) as Ptr, k, n: rows, scale: 1.0, k6: false, kq: 0 };
        let step = if let Order::Plain = order { (8 << 20) / k } else { rows };
        for from in (0..rows).step_by(step) { self.jobs.push(Job::Q8 { name: name.into(), from, rows: step.min(rows - from), to: m, at: 0, order }); }
        Ok(m)
    }
    /// Q8_0 tensors one under the other.
    fn stack(&mut self, parts: &[(String, usize)], k: usize) -> Result<Mat, String> { self.stack_and(parts, k, 0) }
    /// The same with room for `more` bytes right behind.
    fn stack_and(&mut self, parts: &[(String, usize)], k: usize, more: usize) -> Result<Mat, String> {
        let n: usize = parts.iter().map(|p| p.1).sum();
        let w = self.v.get(n * k / 32 * 34 + more);
        let m = Mat { w, s: w + (n * k) as Ptr, k, n, scale: 1.0, k6: false, kq: 0 };
        let mut at = 0;
        for (name, rows) in parts {
            let t = self.g.tensor(name)?;
            if !self.rounds(t) || t.dims != [k, *rows] { return Err(format!("{name}: expected Q8_0 {k} x {rows}, found type {} {:?}", t.ty, t.dims)); }
            let step = (8 << 20) / k;
            for from in (0..*rows).step_by(step) { self.jobs.push(Job::Q8 { name: name.clone(), from, rows: step.min(rows - from), to: m, at, order: Order::Plain }); }
            at += rows;
        }
        Ok(m)
    }
    /// `scale` holds the number of the factor until `finish`.
    fn half(&mut self, parts: &[(String, usize, Order)], k: usize) -> Result<Mat, String> { self.half_of(parts, k, self.exact, 0) }
    /// `exact`: no number may change. `below`: rows of each tensor that are left out.
    fn half_of(&mut self, parts: &[(String, usize, Order)], k: usize, exact: bool, below: usize) -> Result<Mat, String> {
        let n: usize = parts.iter().map(|p| p.1).sum();
        for (name, rows, _) in parts {
            let t = self.g.tensor(name)?;
            if !(is_float(t.ty) || !exact && known(t.ty)) || t.dims[0] != k || t.count() != k * (rows + below) { return Err(format!("{name}: expected BF16 {k} x {rows}, found type {} {:?}", t.ty, t.dims)); }
        }
        let w = self.v.get(n * k * 2);
        self.jobs.push(Job::Half { parts: parts.iter().map(|p| (p.0.clone(), p.1)).collect(), order: parts.iter().map(|p| p.2).collect(), to: w, k, id: self.halves, exact });
        self.halves += 1;
        Ok(Mat { w, s: 0, k, n, scale: (self.halves - 1) as f32, k6: false, kq: 0 })
    }
    /// `down`: with `inject`, the squeeze and under it the four rows that say how much of a result each stream takes. Files made
    /// from the original weights have the two apart ("x_down_inject" is then "x_down" and "x_inject"), and as bf16.
    fn mix(&mut self, norm: &str, down: &str, up: &str, inject: bool) -> Result<Mix, String> {
        let apart = inject && self.g.tensor(down).is_err();
        let (own, rows) = (down.replace("_down_inject", "_down"), down.replace("_down_inject", "_inject"));
        let down = if apart { own.as_str() } else { down };
        let below = if inject && !apart { 4 } else { 0 };
        // the kernels take 8 bits and f16. Any other format becomes f16, which is what reading a prompt does with every matrix
        let other = |l: &Self, name: &str| l.g.tensor(name).map(|t| l.sort == Sort::Any && !is_float(t.ty) && t.ty != gguf::Q8_0);
        let (da, ua) = (other(self, down)?, other(self, up)?);
        let d = if self.eight(self.g.tensor(down)?) && !da { self.q8(down, WIDE, LOW + below, LOW, Order::Plain)? } else { self.half_of(&[(down.into(), LOW, Order::Plain)], WIDE, self.exact && !da, below)? };
        let inj = if apart {
            let t = self.g.tensor(&rows)?;
            if t.count() != 4 * WIDE || !known(t.ty) { return Err(format!("{rows}: expected {} values, found type {} {:?}", 4 * WIDE, t.ty, t.dims)); }
            let v = if self.v.dry { vec![0.0; 4 * WIDE] } else { numbers(t, self.g.read(t, 0, t.count(), &mut Aligned::new())?) };
            self.dev(&v)
        } else if inject {
            let mut b = Aligned::new();
            let t = self.g.tensor(down)?;
            let v = if self.v.dry { vec![0.0; 4 * WIDE] } else { numbers(t, self.g.read(t, LOW * WIDE, 4 * WIDE, &mut b)?) };
            self.dev(&v)
        } else { 0 };
        let u = if ua || !self.eight(self.g.tensor(up)?) { self.half_of(&[(up.into(), WIDE, Order::Streams)], LOW, self.exact && !ua, 0)? } else { self.q8(up, LOW, WIDE, WIDE, Order::Streams)? };
        Ok(Mix { norm: self.floats(norm, WIDE)?, inject: inj, down: d, up: u })
    }
    /// Reads everything that was planned but the experts, whose jobs it returns, with the factors.
    fn run(&mut self, threads: usize, embed: *mut u8, ple: *mut u8) -> Result<(Vec<f32>, Vec<Job>), String> {
        let (later, now) = std::mem::take(&mut self.jobs).into_iter().partition(|j| matches!(j, Job::Experts { .. }));
        Ok((run_all(self.g, now, threads, &Store::none(), [embed, ple], self.halves, (self.four, self.nv, self.iq), &self.kinds, false)?, later))
    }
}
/// Runs the jobs in file order, so the drive sees long sequential runs. Returns the factors.
#[allow(clippy::too_many_arguments)]
fn run_all(g: &Gguf, mut jobs: Vec<Job>, threads: usize, store: &Store, [embed, ple]: [*mut u8; 2], halves: usize, file: (bool, bool, bool), kinds: &[u16], together: bool) -> Result<Vec<f32>, String> {
    // expert by expert if they need a place only until they are whole
    if together { jobs.sort_by_key(|j| if let Job::Experts { b, e0, which, .. } = j { (*b, *e0, *which) } else { (0, 0, 0) }); } else { jobs.sort_by_key(|j| { let (n, f) = match j { Job::Q8 { name, from, .. } => (name.as_str(), *from), Job::Pair { gate, .. } => (gate.as_str(), 0), Job::Head { name, from, .. } => (*name, *from), Job::Rows { name, from, .. } => (name.as_str(), *from), Job::Half { parts, .. } => (parts[0].0.as_str(), 0), Job::Experts { name, e0, .. } => (name.as_str(), *e0), Job::Table { name, from, .. } => (*name, *from), Job::Words { from, .. } => ("token_embd.weight", *from) }; let t = g.tensor(n).unwrap(); (t.file, t.off, f) }); }
    let next = AtomicUsize::new(0);
    let err: Mutex<Option<String>> = Mutex::new(None);
    let scales = Mutex::new(vec![0f32; halves]);
    let host = [0, embed as usize, ple as usize];
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| {
                hip::bind_thread();
                let s = Stream::new();
                let stage = hip::host_alloc(STAGE, false);
                let mut buf = Aligned::new();
                while let Some(j) = jobs.get(next.fetch_add(1, Relaxed)) {
                    if let Err(e) = run(g, j, &mut buf, stage, &s, store, host, &scales, file, kinds) { *err.lock().unwrap() = Some(e); break; }
                }
                s.sync();
                hip::host_free(stage);
            });
        }
    });
    match err.into_inner().unwrap() { Some(e) => Err(e), None => Ok(scales.into_inner().unwrap()) }
}
const STAGE: usize = 9 << 20;

#[allow(clippy::too_many_arguments)]
fn run(g: &Gguf, j: &Job, buf: &mut Aligned, stage: *mut u8, s: &Stream, store: &Store, host: [usize; 3], scales: &Mutex<Vec<f32>>, (four, nv, iq): (bool, bool, bool), kinds: &[u16]) -> Result<(), String> {
    match j {
        Job::Q8 { name, from, rows, to, at, order } => {
            let k = to.k;
            let t = g.tensor(name)?;
            let d = g.read(t, from * k, rows * k, buf)?;
            let own;
            let d = if t.ty == gguf::Q8_0 { d } else { own = as_q8(t, d); &own };
            let (nb, sc) = (k / 32, unsafe { stage.add(rows * k) });
            for r in 0..*rows {
                let q = order.at(r);
                for b in 0..nb {
                    let x = &d[(r * nb + b) * 34..];
                    unsafe {
                        std::ptr::copy_nonoverlapping(x.as_ptr(), sc.add((q * nb + b) * 2), 2);
                        std::ptr::copy_nonoverlapping(x.as_ptr().add(2), stage.add((q * nb + b) * 32), 32);
                    }
                }
            }
            s.copy_h2d(to.w + ((at + from) * k) as Ptr, stage, rows * k);
            s.copy_h2d(to.s + ((at + from) * k / 16) as Ptr, sc, rows * k / 16);
            s.sync();
        }
        Job::Pair { gate, up, to } => {
            let sc = unsafe { stage.add(2 * M * H) };
            for (which, name) in [gate, up].into_iter().enumerate() {
                let t = g.tensor(name)?;
                let d = g.read(t, 0, M * H, buf)?;
                let own;
                let d = if t.ty == gguf::Q8_0 { d } else { own = as_q8(t, d); &own };
                for (i, x) in d.chunks_exact(34).enumerate() {
                    let q = pair_row(which, i / (H / 32)) * (H / 32) + i % (H / 32);
                    unsafe { std::ptr::copy_nonoverlapping(x.as_ptr(), sc.add(q * 2), 2); std::ptr::copy_nonoverlapping(x.as_ptr().add(2), stage.add(q * 32), 32); }
                }
            }
            s.copy_h2d(to.w, stage, 2 * M * H);
            s.copy_h2d(to.s, sc, 2 * M * H / 16);
            s.sync();
        }
        Job::Head { name, from, rows, to } => {
            let t = g.tensor(name)?;
            let d = g.read(t, from * H, rows * H, buf)?;
            let part = kq::parts(stage, rows * H);
            for (i, b) in d.chunks_exact(t.bytes_of(256)).enumerate() { unsafe { kq::store(t.ty, &kq::read(t.ty, b), part, i, |c| i * 8 + c) }; }
            let (n, first) = (VOCAB * H, from * H);
            for (i, (at, per)) in [(0, 2), (kq::sc_at(n), 16), (kq::sup_at(n), 64), (kq::ext_at(n), 4)].into_iter().enumerate() { s.copy_h2d(*to + (at + first / per) as Ptr, part[i], rows * H / per); }
            s.sync();
        }
        Job::Words { from, rows } => {
            let t = g.tensor("token_embd.weight")?;
            let d = g.read(t, from * H, rows * H, buf)?;
            let part = kq::parts_in(t.ty, host[1] as *mut u8, VOCAB * H);
            for (i, b) in d.chunks_exact(t.bytes_of(256)).enumerate() { let i = from * H / 256 + i; unsafe { kq::store(t.ty, &kq::read(t.ty, b), part, i, |c| i * 8 + c) }; }
        }
        Job::Rows { name, from, rows, to, n, at, ty } => {
            let t = g.tensor(name)?;
            let k = t.dims[0];
            let d = g.read(t, from * k, rows * k, buf)?;
            if is_float(*ty) { // as in the file
                for (i, c) in d.chunks(STAGE).enumerate() {
                    unsafe { std::ptr::copy_nonoverlapping(c.as_ptr(), stage, c.len()) };
                    s.copy_h2d(*to + ((at + from) * k * 2 + i * STAGE) as Ptr, stage, c.len());
                    s.sync();
                }
                return Ok(());
            }
            let (own, mut from_ty) = (if any::own(t.ty) == *ty { vec![] } else { as_q8(t, d) }, t.ty);
            let d = if own.is_empty() { d } else { from_ty = *ty; &own };
            let part = kq::parts_in(*ty, stage, rows * k);
            for (i, b) in d.chunks_exact(kq::bytes(from_ty)).enumerate() { unsafe { kq::store(*ty, &kq::read(from_ty, b), part, i, |c| i * 8 + c) }; }
            let (all, first) = (n * k, (at + from) * k);
            // low bits, scales, the f16 (per 256 weights, or per 32 if they are added); then the upper bits, if the format has any
            let upper = match kq::upper(*ty, 32) { 0 => 0, n => 32 / n };
            for (i, (at, per)) in [(0, 2), (kq::sc_at(all), 16), (kq::sup_at(all), if kq::adds(*ty) { 16 } else { 64 }), (kq::ext_of(*ty, all), upper)].into_iter().enumerate() { if per != 0 { s.copy_h2d(*to + (at + first / per) as Ptr, part[i], rows * k / per); } }
            s.sync();
        }
        Job::Half { parts, order, to, k, id, exact } => {
            let n: usize = parts.iter().map(|p| p.1).sum();
            let mut v = vec![0f32; n * k];
            let mut at = 0;
            for ((name, rows), o) in parts.iter().zip(order) {
                let t = g.tensor(name)?;
                let d = g.read(t, 0, rows * k, buf)?;
                let all = if matches!(t.ty, gguf::BF16 | gguf::Q8_0) { vec![] } else { numbers(t, d) };
                for r in 0..*rows {
                    let base = if let Order::Pair(_) = o { 0 } else { at }; // pairs interleave over the whole matrix
                    let y = &mut v[(base + o.at(r)) * k..][..*k];
                    if t.ty == gguf::BF16 { for (y, x) in y.iter_mut().zip(d[r * k * 2..].chunks_exact(2)) { *y = f32::from_bits((u16::from_le_bytes([x[0], x[1]]) as u32) << 16); } }
                    else if t.ty == gguf::Q8_0 { for (y, x) in y.chunks_exact_mut(32).zip(d[r * k / 32 * 34..].chunks_exact(34)) { let s = f16_to_f32(u16::from_le_bytes([x[0], x[1]])); for i in 0..32 { y[i] = x[2 + i] as i8 as f32 * s; } } }
                    else { y.copy_from_slice(&all[r * k..][..*k]); }
                }
                at += rows;
            }
            let (h, scale) = halves(&v, *exact).map_err(|e| format!("{}: {e}", parts[0].0))?;
            scales.lock().unwrap()[*id] = scale;
            for (i, c) in h.chunks(STAGE / 2).enumerate() {
                unsafe { std::ptr::copy_nonoverlapping(c.as_ptr() as *const u8, stage, c.len() * 2) };
                s.copy_h2d(to + (i * (STAGE / 2) * 2) as Ptr, stage, c.len() * 2);
                s.sync();
            }
        }
        Job::Experts { name, b, e0, e1, which } => {
            let n = H * M;
            let t = g.tensor(name)?;
            let d = g.read(t, e0 * n, (e1 - e0) * n, buf)?;
            if iq {
                let (k, at, all) = if *which < 2 { (H, 0, iq::N1) } else { (M, iq::DOWN_AT, iq::N2) };
                let mut w = [0f32; 256];
                for (i, x) in d.chunks_exact(t.bytes_of(256)).enumerate() {
                    let (e, r, c) = (e0 + i * 256 / n, i * 256 % n / k, i * 256 % k / 32);
                    let q = if *which < 2 { pair_row(*which, r) } else { r };
                    let block = if iq::form(t.ty).is_some() { iq::read(t.ty, x) } else {
                        // the draft head as other files have it: rounded, its guesses are all checked
                        if t.ty == gguf::Q8_0 { for (w, x) in w.chunks_exact_mut(32).zip(x.chunks_exact(34)) { let sc = f16_to_f32(u16::from_le_bytes([x[0], x[1]])); for j in 0..32 { w[j] = x[2 + j] as i8 as f32 * sc; } } }
                        else { w.copy_from_slice(&numbers(t, x)); }
                        iq::round(&w)
                    };
                    let to = unsafe { iq::parts(store.load_to(b * EXPERTS + e).add(at), all) };
                    unsafe { iq::store(&block, to, q * (k / 256) + c / 8, |j| place(q, c + j, k / 32)) };
                }
                for e in *e0..*e1 { store.loaded(b * EXPERTS + e, iq::SLOT, stage, s); }
                return Ok(());
            }
            if nv {
                let (k, all, base) = if *which < 2 { (H, nv::N1, 0) } else { (M, nv::N2, nv::DOWN_AT) };
                let dst: Vec<*mut u8> = (*e0..*e1).map(|e| store.load_to(b * EXPERTS + e)).collect();
                // where the 32 weights from weight `i` of expert `e0 + e` on go
                let to = |e: usize, i: usize| { let (r, c) = (i / k, i % k / 32); (unsafe { dst[e].add(base) }, place(if *which < 2 { pair_row(*which, r) } else { r }, c, k / 32)) };
                // every expert has a factor for each of its three matrices
                let factors = if t.ty == gguf::NVFP4 {
                    for (i, x) in d.chunks_exact(36).enumerate() {
                        let (e, i) = (i * 64 / n, i * 64 % n);
                        let (m, a) = to(e, i);
                        unsafe { nv::store(x, m, all, [a, to(e, i + 32).1]) };
                    }
                    g.floats(&name.replace(".weight", ".scale"))?
                } else { // the draft head as other files have it: rounded to NVFP4, its guesses are all checked
                    let own;
                    let d = if t.ty == gguf::Q8_0 { d } else { own = as_q8(t, d); &own };
                    let mut w = [0f32; 32];
                    for (i, x) in d.chunks_exact(34).enumerate() {
                        let sc = f16_to_f32(u16::from_le_bytes([x[0], x[1]]));
                        for j in 0..32 { w[j] = x[2 + j] as i8 as f32 * sc; }
                        let (m, a) = to(i * 32 / n, i * 32 % n);
                        unsafe { nv::round(&w, m, all, a) };
                    }
                    vec![1.0; EXPERTS]
                };
                for (i, e) in (*e0..*e1).enumerate() {
                    unsafe {
                        (dst[i].add(nv::FACTORS_AT + which * 4) as *mut f32).write_unaligned(factors[e]);
                        // what follows the factors belongs to no matrix: the same bytes in every copy
                        if *which == 0 { std::ptr::write_bytes(dst[i].add(nv::FACTORS_AT + 12), 0, nv::SLOT - nv::FACTORS_AT - 12); }
                    }
                    store.loaded(b * EXPERTS + e, nv::SLOT, stage, s);
                }
                return Ok(());
            }
            if four && kinds[*b] as usize >= kq::KINDS.len() { // any.rs: the smallest of its numbers is larger than all of these
                let kind = kinds[*b] as usize;
                let ty = any::types(kind)[*which];
                for (i, x) in d.chunks_exact(t.bytes_of(256)).enumerate() {
                    let (e, i) = (e0 + i * 256 / n, i * 256 % n);
                    let at = any::seats(*which, i);
                    let to = any::parts_of(store.load_to(b * EXPERTS + e), kind, *which);
                    unsafe { if any::expert_own(t.ty) == ty { kq::put(t.ty, ty, x, to, i / 256, |j| at[j]) } else { kq::store(ty, &kq::round(ty, numbers(t, x)[..].try_into().unwrap()), to, i / 256, |j| at[j]) } };
                }
                for e in *e0..*e1 { store.loaded(b * EXPERTS + e, any::used(kind), stage, s); }
                return Ok(());
            }
            if four {
                let kind = kinds[*b] as usize;
                let ty = if *which < 2 { kq::KINDS[kind].0 } else { kq::KINDS[kind].1 };
                for (i, x) in d.chunks_exact(t.bytes_of(256)).enumerate() {
                    let (e, i) = (e0 + i * 256 / n, i * 256 % n);
                    let more = store.apart.get(*b).map_or(std::ptr::null_mut(), |&(p, each)| p.wrapping_add(e * each));
                    let to = kq::parts_of(store.load_to(b * EXPERTS + e), more, kind, *which == 2);
                    // a draft head with experts in other formats: rounded, its guesses are all checked
                    let block = if t.ty == ty { kq::read(ty, x) } else { kq::round(ty, numbers(t, x)[..].try_into().unwrap()) };
                    unsafe { kq::store(ty, &block, to, kq::pair(*which, i), |j| kq::seat(*which, i + j * 32)) };
                }
                for e in *e0..*e1 { store.loaded(b * EXPERTS + e, kq::used(kinds[*b] as usize), stage, s); }
                return Ok(());
            }
            let own;
            let d = if t.ty == gguf::Q8_0 { d } else { own = as_q8(t, d); &own };
            let nb = if *which < 2 { H / 32 } else { M / 32 };
            for e in *e0..*e1 {
                let src = &d[(e - e0) * n / 32 * 34..];
                let dst = store.load_to(b * EXPERTS + e);
                let (w, scl) = if *which < 2 { (0, W1) } else { (W1 + S1, W1 + S1 + W2) };
                for i in 0..n / 32 {
                    let (r, c) = (i / nb, i % nb);
                    let q = place(if *which < 2 { pair_row(*which, r) } else { r }, c, nb);
                    unsafe {
                        std::ptr::copy_nonoverlapping(src.as_ptr().add(i * 34), dst.add(scl + q * 2), 2);
                        std::ptr::copy_nonoverlapping(src.as_ptr().add(i * 34 + 2), dst.add(w + q * 32), 32);
                    }
                }
                store.loaded(b * EXPERTS + e, experts::SLOT, stage, s);
            }
        }
        Job::Table { name, from, rows, to } => {
            let t = g.tensor(name)?;
            let k = t.dims[0];
            let d = g.read(t, from * k, rows * k, buf)?;
            unsafe { std::ptr::copy_nonoverlapping(d.as_ptr(), (host[*to] as *mut u8).add(t.bytes_of(from * k)), d.len()) };
        }
    }
    Ok(())
}
/// bf16 values as f16 ones times a power of two. A bf16 number has 8 significant bits and an f16 number 11, so only values some
/// 2^32 times smaller than the largest one would lose anything; a matrix where that matters is refused.
fn halves(v: &[f32], exact: bool) -> Result<(Vec<u16>, f32), String> {
    let top = v.iter().fold(0f32, |a, x| a.max(x.abs()));
    let up = 2f32.powi(14 - top.log2().floor() as i32);
    let mut h = vec![0u16; v.len()];
    for (h, v) in h.chunks_mut(16).zip(v.chunks(16)) { for i in 0..v.len() { h[i] = gguf::f32_to_f16(v[i] * up); } }
    let worst = h.iter().zip(v).fold(0f32, |a, (h, v)| a.max((f16_to_f32(*h) / up - v).abs()));
    if exact && worst > top * 1e-10 { return Err(format!("its values do not fit into f16 (error {worst:e} of {top:e})")); }
    Ok((h, 1.0 / up))
}

impl Model {
    /// Whether the experts have 4 bits in the K formats, or NVFP4, or are i-quants, and how the n-gram table is stored (in a file with
    /// i-quants it has 4 bits like a 4-bit file's); or why this table cannot be used.
    pub fn formats(g: &Gguf) -> Result<(bool, bool, bool, PleKind), String> { Ok(Self::way(g)?.0) }
    /// Which sort of a 3- or 4-bit file it is, or `Any`. Any other file: `Four`, which then means nothing.
    pub fn sort(g: &Gguf) -> Sort { Self::way(g).map_or(if NEXT { Sort::Next } else { Sort::Four }, |w| w.1) }
    /// The formats and the sort. Kernels made for a few formats come first; a file that they cannot take, with every format it has,
    /// is `Any`. PYROCLAST_ANY=1 sends every file there, to compare the two.
    fn way(g: &Gguf) -> Result<((bool, bool, bool, PleKind), Sort), String> {
        let few = Self::few(g).and_then(|f| { let s = Self::few_sort(g); Self::fits(g, f, s).map(|_| (f, s)) });
        if few.is_ok() && std::env::var("PYROCLAST_ANY").as_deref() != Ok("1") { return few; }
        let t = g.tensor("per_layer_token_embd.weight").map_err(|e| format!("{e}: if it is in a file of its own, name that with --ple"))?;
        if !(gguf::is_table(t.ty) && t.ty != gguf::F8 || gguf::is_more_table(t.ty)) { return Err(format!("{}: type {} {:?} is not supported", t.name, t.ty, t.dims)); }
        ple_rows(t)?;
        let f = (true, false, false, PleKind::Native);
        Self::fits(g, f, Sort::Any).map(|_| (f, Sort::Any))
    }
    /// Plans to load the file with these kernels, without doing it.
    fn fits(g: &Gguf, (four, nv, iq, kind): (bool, bool, bool, PleKind), sort: Sort) -> Result<(), String> { Self::plan(&mut Loader::new(g, true, (four, nv, iq), sort, true), kind).map(|_| ()) }
    fn few(g: &Gguf) -> Result<(bool, bool, bool, PleKind), String> {
        let ty = g.tensor("blk.0.ffn_gate_exps.weight")?.ty;
        let (nv, iq) = (ty == gguf::NVFP4, Self::iquants(g));
        let four = !nv && !iq && ty != gguf::Q8_0;
        if NEXT && !four { return Err(format!("blk.0.ffn_gate_exps.weight: type {ty} is not supported here")); } // it has kernels for UD-Q4_K_XL, and those of any.rs
        let t = g.tensor("per_layer_token_embd.weight").map_err(|e| format!("{e}: if it is in a file of its own, name that with --ple"))?;
        let kind = ple_ty_ok(t.ty, four || iq, nv)?;
        ple_rows(t)?;
        Ok((four, nv, iq, kind))
    }
    fn few_sort(g: &Gguf) -> Sort {
        if NEXT { return Sort::Next; }
        let ty = |b: usize, m: &str| g.tensor(&format!("blk.{b}.ffn_{m}_exps.weight")).map_or(u32::MAX, |t| t.ty);
        if matches!(ty(0, "gate"), gguf::IQ3_S | gguf::IQ4_XS) && !Self::iquants(g) { return Sort::Three; }
        let all = |s: Sort| (0..BLOCKS).all(|b| s.find(ty(b, "gate"), ty(b, "down")).is_some());
        if !all(Sort::Four) && ty(0, "gate") != gguf::Q8_0 && all(Sort::Mixed) { Sort::Mixed } else { Sort::Four }
    }
    /// Bytes of a file's experts that lie apart, see kq.rs: always in VRAM, and in RAM for the processor.
    fn apart(g: &Gguf, draft: bool) -> usize {
        if Self::sort(g) != Sort::Mixed { return 0; }
        let ty = |b: usize, m: &str| g.tensor(&format!("blk.{b}.ffn_{m}_exps.weight")).map_or(u32::MAX, |t| t.ty);
        (0..BLOCKS + draft as usize).filter_map(|b| Sort::Mixed.find(ty(b, "gate"), ty(b, "down"))).map(|k| EXPERTS * kq::apart(k)).sum()
    }
    /// Whether the experts are i-quants (GSQ-RCO): both matrices of an expert of block 0. A 3-bit file may have IQ3_S for gate and up
    /// too, but its down is always Q4_K.
    fn iquants(g: &Gguf) -> bool { ["gate", "down"].iter().all(|m| g.tensor(&format!("blk.0.ffn_{m}_exps.weight")).is_ok_and(|t| iq::form(t.ty).is_some())) }
    /// Bytes: of the n-gram table, of an expert and of all of them in RAM, the draft head's included if there is one, and of what always lies in VRAM.
    pub fn sizes(g: &Gguf, draft: bool) -> Result<(usize, usize, usize, usize), String> {
        let (four, nv, iq, _) = Self::formats(g)?;
        let t = g.tensor("per_layer_token_embd.weight")?;
        let sort = Self::sort(g);
        let of = |b: usize| any::used(Loader::new(g, b < BLOCKS, (four, nv, iq), sort, true).kind(b).map_or(any::kind([any::ROUGH; 3]).unwrap(), |k| k as usize));
        let one = if sort == Sort::Any { (0..MOE).map(of).max().unwrap().next_multiple_of(4096) } else { slot(four, sort, nv, iq) };
        let apart = Self::apart(g, draft);
        let other: usize = g.tensors.values().filter(|t| !t.name.contains("_exps") && !t.name.ends_with("token_embd.weight")).map(|t| t.try_bytes_of(t.count()).unwrap_or(0)).sum();
        let ty = |b: usize, m: &str| g.tensor(&format!("blk.{b}.ffn_{m}_exps.weight")).map_or(u32::MAX, |t| t.ty);
        let experts = if sort == Sort::Any { (0..MOE + draft as usize).map(|b| EXPERTS * of(b).next_multiple_of(4096)).sum() } else if NEXT { (0..MOE + draft as usize).map(|b| EXPERTS * kq::used(Sort::Next.find(ty(b, "gate"), ty(b, "down")).unwrap_or(kq::NEXT)).next_multiple_of(4096)).sum() } else { (MOE + draft as usize) * EXPERTS * one };
        Ok((t.bytes_of(t.count()), one, experts + apart, other + apart))
    }
    /// The n-gram table where it lies in the file.
    pub fn table(g: &Gguf) -> Result<Rows, String> {
        let t = g.tensor("per_layer_token_embd.weight")?;
        Rows::open(Place { path: g.paths[t.file].clone(), off: t.off, row: t.bytes_of(PLE_W), rows: ple_rows(t)? })
    }
    /// `rows`: the n-gram table, if it is to stay on the SSD.
    pub fn load(g: &Gguf, draft: Option<&Gguf>, threads: usize, rows: Option<Rows>) -> Result<Model, String> {
        match g.meta.get("general.architecture") {
            Some(gguf::Value::Str(s)) if s == b"qwen4exp" => {}
            a => return Err(format!("not a Qwen4 file: {a:?}")),
        }
        for (k, want) in [("embedding_length", H), ("expert_count", EXPERTS), ("expert_used_count", KX)] {
            if g.int(&format!("qwen4exp.{k}")).is_some_and(|v| v as usize != want) { return Err(format!("qwen4exp.{k} is not {want}, so this is not {NAME}")); }
        }
        let (four, nv, iq, ple_kind) = Self::formats(g)?;
        let (table_t, sort) = (g.tensor("per_layer_token_embd.weight")?, Self::sort(g));
        let table_rows = ple_rows(table_t)?;
        let (mixed, all) = (four && sort == Sort::Mixed, sort == Sort::Any);
        let mut l = Loader::new(g, true, (four, nv, iq), sort, false);
        let Plan { mut blocks, mut ple, mut head_mix, head, rot } = Self::plan(&mut l, ple_kind)?;
        let words = g.tensor("token_embd.weight")?;
        let raw = !all || is_float(words.ty); // as they are in the file
        for from in (0..VOCAB).step_by(4096) { let rows = 4096.min(VOCAB - from); l.jobs.push(if raw { Job::Table { name: "token_embd.weight", from, rows, to: 1 } } else { Job::Words { from, rows } }); }
        if rows.is_none() { for from in (0..table_rows).step_by(65536) { l.jobs.push(Job::Table { name: "per_layer_token_embd.weight", from, rows: 65536.min(table_rows - from), to: 2 }); } }
        let t = std::time::Instant::now();
        let (n, table) = ((if raw { words.bytes_of(VOCAB * H) } else { kq::size(words.ty, VOCAB * H) }).next_multiple_of(4096), table_t.bytes_of(table_t.count()).next_multiple_of(4096));
        let (embed, mut embed_dev) = gpu_host(n)?;
        if all { assert!(embed_dev % 4096 == 0); embed_dev += words.ty as Ptr; }
        let (grams, grams_dev) = if rows.is_some() { (std::ptr::null_mut(), 0) } else { gpu_host(table)? };
        let table = if rows.is_some() { crate::rows::CACHE } else { table };
        mem::told(if rows.is_some() { n } else { n + table }, 0, t);
        let (scales, main) = l.run(threads, embed, grams)?;
        let mut later = [main, vec![]];
        let fix = |m: &mut Mat| if m.half() { m.scale = scales[m.scale as usize]; };
        let mut vram = l.v.total;
        let mut kinds = std::mem::take(&mut l.kinds);
        let draft = match draft { None => None, Some(g) => { let (d, n, jobs) = Draft::load(g, threads, (four, nv, iq), sort, &mut kinds)?; vram += n; later[1] = jobs; Some(d) } };
        for b in &mut blocks {
            for m in [&mut b.amix.down, &mut b.amix.up, &mut b.fmix.down, &mut b.fmix.up, &mut b.moe.router, &mut b.moe.s1, &mut b.moe.s2] { fix(m); }
            match &mut b.mixer { Mixer::Gdn(g) => { fix(&mut g.proj); fix(&mut g.ba); g.rest.iter_mut().for_each(fix); fix(&mut g.out); } Mixer::Attn(a) => { fix(&mut a.proj); fix(&mut a.idx); a.rest.iter_mut().for_each(fix); fix(&mut a.out); } }
        }
        fix(&mut ple.kv);
        fix(&mut ple.rest);
        fix(&mut head_mix.down);
        fix(&mut head_mix.up);
        ple.table = grams_dev;
        let apart: usize = if mixed { kinds.iter().map(|&k| EXPERTS * kq::apart(k as usize)).sum() } else { 0 };
        let classes = if all { Sizes::of(&kinds.iter().map(|&k| any::used(k as usize)).collect::<Vec<_>>()) } else if NEXT { Sizes::of(&kinds.iter().map(|&k| kq::used(k as usize)).collect::<Vec<_>>()) } else { (vec![0; BLOCKS + 1], Sizes::one(slot(four, sort, nv, iq))) };
        let eps = match g.meta.get("qwen4exp.attention.layer_norm_rms_epsilon") { Some(gguf::Value::Float(f)) => *f as f32, _ => 1e-6 };
        Ok(Model { blocks, ple, head_mix, head, rot, store: Store::none(), classes, names: vec![], source: None, later, host: n + table + apart, four, s: l.s, sort, nv, iq, kinds, embed_dev, eps, ctx: (g.int("qwen4exp.context_length").unwrap_or(1 << 20) as usize).min(1 << 20), vram, draft, rows, sidecar: None })
    }
    /// Where everything goes that is not an expert or a table, and what has to be read for it. Fails if the kernels of `l` cannot take
    /// what the file has.
    fn plan(l: &mut Loader, ple_kind: PleKind) -> Result<Plan, String> {
        let (g, four, nv, iq, sort) = (l.g, l.four, l.nv, l.iq, l.sort);
        let (mixed, all) = (four && sort == Sort::Mixed, sort == Sort::Any);
        let mut blocks = vec![];
        for b in 0..BLOCKS {
            let n = |s: &str| format!("blk.{b}.{s}.weight");
            let amix = l.mix(&n("hc_attn_norm"), &n("hc_attn_down_inject"), &n("hc_attn_up"), true)?;
            let mixer = if b % 4 == 3 {
                let (main, idx) = ([(n("attn_q"), AH * 512), (n("attn_k"), 512), (n("attn_v"), 512)], [(n("indexer.q_proj"), 512), (n("indexer.k_proj"), 128)]);
                // with experts in i-quants: the queries as the file has them (a K format or IQ4_XS), all other rows together (bf16)
                let [proj, idx, rest @ ..] = if all { l.several(&[&main[..], &idx[..]].concat(), H)? } else { let (proj, idx) = if iq { (l.dense(&main[..1], H)?, l.dense(&[&main[1..], &idx[..]].concat(), H)?) } else if four || nv { (l.stack(&main, H)?, l.dense(&idx, H)?) } else { (l.dense(&[&main[..], &idx[..]].concat(), H)?, Mat::default()) }; [proj, idx, Mat::default(), Mat::default(), Mat::default()] };
                Mixer::Attn(Attn {
                    layer: b / 4, proj, idx, rest, out: l.out(&n("attn_output"), AH * 256)?,
                    nq: l.floats(&n("attn_q_norm"), 256)?, nk: l.floats(&n("attn_k_norm"), 256)?, niq: l.floats(&n("indexer.q_norm"), 128)?, nik: l.floats(&n("indexer.k_norm"), 128)?,
                })
            } else {
                let (main, ba) = ((n("attn_qkv_gate"), GCONV + HV * 128), n("ssm_beta_alpha"));
                // files made from the original weights have the four parts apart, beta and alpha as bf16
                let apart = g.tensor(&main.0).is_err();
                let [proj, ba, rest @ ..] = if all {
                    let first = if apart { vec![(n("attn_qkv"), GCONV), (n("attn_gate"), HV * 128)] } else { vec![main] };
                    let last = if g.tensor(&ba).is_err() { vec![(n("ssm_beta"), HV), (n("ssm_alpha"), HV)] } else { vec![(ba, 2 * HV)] };
                    l.several(&[first, last].concat(), H)?
                } else { let (proj, ba) = if apart { (l.dense(&[(n("attn_qkv"), GCONV), (n("attn_gate"), HV * 128)], H)?, l.half(&[(n("ssm_beta"), HV, Order::Plain), (n("ssm_alpha"), HV, Order::Plain)], H)?) }
                    else if four && l.eight(g.tensor(&ba)?) { (l.stack(&[main, (ba, 2 * HV)], H)?, Mat::default()) } else { (l.dense(&[main], H)?, if l.eight(g.tensor(&ba)?) { l.q8(&ba, H, 2 * HV, 2 * HV, Order::Plain)? } else { l.half(&[(ba, 2 * HV, Order::Plain)], H)? }) }; [proj, ba, Mat::default(), Mat::default()] };
                Mixer::Gdn(Gdn {
                    proj, ba, rest, out: l.out(&n("ssm_out"), HV * 128)?,
                    conv: l.floats(&n("ssm_conv1d"), 4 * GCONV)?, a: l.floats(&format!("blk.{b}.ssm_a"), HV)?, dt: l.floats(&format!("blk.{b}.ssm_dt.bias"), HV)?, norm: l.floats(&n("ssm_norm"), 128)?,
                })
            };
            let fmix = l.mix(&n("hc_ffn_norm"), &n("hc_ffn_down_inject"), &n("hc_ffn_up"), true)?;
            let moe = l.moe(b)?;
            l.experts(b)?;
            blocks.push(Block { amix, mixer, fmix, moe });
        }
        let n = |s: &str| format!("blk.1.{s}.weight");
        let both = [(n("ple_key"), WIDE), (n("ple_value"), H)];
        let [kv, rest] = if all { l.several(&both, H)? } else { [l.dense(&both, H)?, Mat::default()] };
        let mut ple = Ple {
            kv, rest, nk: l.floats(&n("ple_norm_key"), WIDE)?, nq: l.floats(&n("ple_norm_query"), WIDE)?, nc: l.floats(&n("ple_norm_conv"), WIDE)?,
            conv: l.floats(&n("ple_conv1d"), 4 * WIDE)?, table: 0, scale: 0.0, kind: ple_kind,
        };
        if all { ple.scale = f32::from_bits(g.tensor("per_layer_token_embd.weight")?.ty); }
        if nv && ple_kind == PleKind::Native && !l.v.dry { ple.scale = *g.floats("per_layer_token_embd.scale")?.first().ok_or("per_layer_token_embd.scale is empty")?; }
        let head_mix = l.mix("output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", false)?;
        let head = if g.tensor("output.weight")?.ty == gguf::Q6_K && g.tensor("output.weight")?.dims == [H, VOCAB] {
            let w = l.v.get(kq::size(gguf::Q6_K, H * VOCAB));
            for from in (0..VOCAB).step_by(4096) { l.jobs.push(Job::Head { name: "output.weight", from, rows: 4096.min(VOCAB - from), to: w }); }
            Mat { w, s: 0, k: H, n: VOCAB, scale: 1.0, k6: true, kq: 0 }
        } else if all { let [head] = l.several(&[("output.weight".into(), VOCAB)], H)?; head } else { l.q8("output.weight", H, VOCAB, VOCAB, Order::Plain)? };
        let turn = |p: usize| (0..32).flat_map(move |i| { let a = p as f64 * 1e7f64.powf(-(i as f64) / 32.0); [a.cos() as f32, a.sin() as f32] });
        let rot: Vec<f32> = (0..1024).flat_map(turn).chain((0..1024).flat_map(|p| turn(p * 1024))).collect();
        let rot = l.dev(&rot);
        let small = four && !mixed && !NEXT; // words in 4 bits
        let t = g.tensor("token_embd.weight")?;
        let ty = if all && (any::ALL.contains(&t.ty) || matches!(t.ty, gguf::BF16 | gguf::F16)) { t.ty } else if iq { gguf::BF16 } else if small { gguf::IQ4_NL } else { gguf::Q8_0 };
        if t.ty != ty || t.dims != [H, VOCAB] { return Err(format!("token_embd.weight: expected type {ty}, {H} x {VOCAB}, found type {} {:?}", t.ty, t.dims)); }
        Ok(Plan { blocks, ple, head_mix, head, rot })
    }
    /// Loads the experts into `places` places in RAM; the ones with an address in `direct` end up there, in VRAM, and only there.
    /// Those in `skip` stay on the SSD.
    pub fn load_experts(&mut self, g: &Gguf, draft: Option<&Gguf>, threads: usize, (sizes, places): (Sizes, usize), direct: Vec<Ptr>, skip: &[bool], repack: Option<std::path::PathBuf>) -> Result<(), String> {
        let (t, all) = (std::time::Instant::now(), direct.len());
        if skip.get(MOE * EXPERTS..).is_some_and(|s| s.contains(&true)) { return Err("the draft head's experts cannot stay on the SSD".into()); }
        let class = if self.paged() { (0..all).map(|e| self.class(e)).collect() } else { vec![] };
        let group = if self.paged() { sizes.group() * if places < all { 1 } else { 8 } } else if places < all { 64 } else { EXPERTS };
        self.store = Store::sized(sizes, class, places, group, 3, direct, skip.contains(&true))?;
        mem::told(self.store.sizes.at(self.store.locked), self.store.places - self.store.locked, t);
        if self.mixed() {
            for &k in &self.kinds { let each = kq::apart(k as usize); self.store.apart.push((if each > 0 { mem::big_host(each * EXPERTS)? } else { std::ptr::null_mut() }, each)); }
        }
        let [mut main, more] = std::mem::take(&mut self.later);
        if self.store.on_ssd {
            self.source = Some(g.twin()?);
            self.names = vec![String::new(); MOE * 3];
            for j in &main { if let Job::Experts { name, b, which, .. } = j { self.names[b * 3 + which] = name.clone(); } }
        }
        // in small portions if RAM is short, and only what does not stay on the SSD
        if places < all {
            let n = if self.store.on_ssd { 1 } else { self.store.sizes.at_once(threads) };
            main = main.into_iter().flat_map(|j| match j {
                Job::Experts { name, b, e0, e1, which } => (e0..e1).step_by(n).filter(|e| !skip[b * EXPERTS + e]).map(|e| Job::Experts { name: name.clone(), b, e0: e, e1: (e + n).min(e1), which }).collect(),
                j => vec![j],
            }).collect();
        }
        for (g, jobs) in [(Some(g), main), (draft, more)] {
            if let Some(g) = g { run_all(g, jobs, threads, &self.store, [std::ptr::null_mut(); 2], 0, (self.four, self.nv, self.iq), &self.kinds, places < all)?; }
        }
        // Of an expert that stays on the SSD, what lies apart is needed all the same: it is read once, into a spare place.
        let miss: Vec<usize> = (0..MOE * EXPERTS).filter(|&e| skip[e] && self.store.apart.get(e / EXPERTS).is_some_and(|a| a.1 > 0)).collect();
        if !miss.is_empty() {
            let (next, err) = (std::sync::atomic::AtomicUsize::new(0), Mutex::new(None));
            let me = &*self;
            std::thread::scope(|sc| for _ in 0..threads {
                sc.spawn(|| {
                    let work = || -> Result<(), String> {
                        let (g, mut buf) = (me.source.as_ref().unwrap().twin()?, Aligned::new());
                        while let Some(&e) = miss.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                            me.store.begin(e, me.store.take(0).ok_or("no spare place in RAM")?.0, 3);
                            for which in 0..3 { me.load_part(&g, e, which, &mut buf, &Stream::nowhere())?; }
                            me.store.release(e);
                        }
                        Ok(())
                    };
                    if let Err(e) = work() { *err.lock().unwrap() = Some(e); }
                });
            });
            if let Some(e) = err.into_inner().unwrap() { return Err(e); }
        }
        // what lies apart goes to VRAM, behind the shared expert's second matrix
        let s = self.s;
        let moes = self.blocks.iter().map(|b| &b.moe).chain(self.draft.iter().map(|d| &d.moe));
        for (q, &(p, each)) in moes.zip(&self.store.apart) { if each > 0 { s.copy_h2d(q.s2.w + (H * M / 32 * 34) as Ptr, p, each * EXPERTS); s.sync(); } }
        if NEXT && self.four && self.store.on_ssd {
            if let Some(dir) = repack { self.setup_sidecar(g, skip, threads, &dir); }
        }
        Ok(())
    }
    /// Loads part `which` of expert `id` into its place in RAM, by itself. When the expert has a copy in the sidecar (already
    /// repacked), its pages are read straight into the place: no conversion.
    pub fn load_part(&self, g: &Gguf, id: usize, which: usize, buf: &mut Aligned, s: &Stream) -> Result<(), String> {
        if NEXT && self.four {
            if let Some(sc) = &self.sidecar {
                let total = self.store.pieces[0] as usize;
                let idx = id;
                let (b, e) = (id / EXPERTS, id % EXPERTS);
                let kind = self.kinds[b] as usize;
                let blob = self.blob_bytes(kind);
                let o = sc.offs.get(idx).map_or(0, |x| x.load(Relaxed));
                if o != 0 && which < total && blob <= self.store.sizes.of_class(self.store.class(idx)) {
                    let (bo, n) = part_span(blob, which, total);
                    let place = self.store.load_to(idx);
                    let dst = unsafe { std::slice::from_raw_parts_mut(place.add(bo), n) };
                    if read_sidecar_part(sc, idx, o, blob, total, which, dst) {
                        self.store.loaded(idx, self.expert_bytes(kind), std::ptr::null_mut(), s);
                        return Ok(());
                    }
                    // The entry proved unreadable (read_sidecar_part dropped it for the rest of the run): write
                    // this part from the model file instead.
                    let mut whole = Aligned::new();
                    whole.reserve(blob);
                    let apart = if self.mixed() { kq::apart(kind) } else { 0 };
                    let mut more = Aligned::new();
                    if apart > 0 { more.reserve(apart); }
                    let more_ptr = if apart > 0 { more.slice().as_mut_ptr() } else { std::ptr::null_mut() };
                    for w in 0..3 { self.repack_matrix(g, b, e, w, whole.slice().as_mut_ptr(), more_ptr, buf, 0..(H * M / 256))?; }
                    dst.copy_from_slice(&whole.slice()[bo..bo + n]);
                    self.store.loaded(idx, self.expert_bytes(kind), std::ptr::null_mut(), s);
                    return Ok(());
                }
            }
        }
        let name = match self.names.get(id / EXPERTS * 3 + which) {
            Some(n) if !n.is_empty() => n.clone(),
            _ => return Err(format!("expert {id} part {which}: only the model's experts can come from the SSD")),
        };
        let j = Job::Experts { name, b: id / EXPERTS, e0: id % EXPERTS, e1: id % EXPERTS + 1, which };
        run(g, &j, buf, std::ptr::null_mut(), s, &self.store, [0; 3], &Mutex::new(vec![]), (self.four, self.nv, self.iq), &self.kinds)
    }
    /// Repacks blocks `blocks` (of 256 weights each) of matrix `which` (0 gate, 1 up, 2 down) of expert `b * EXPERTS + e` into `base`,
    /// the start of its slot (in RAM or in a sidecar buffer): the same bytes `Job::Experts` puts into a place. `more`: scratch of
    /// `kq::apart(kind)` bytes for the upper bits that mixed-format kinds hold apart, or null when `kind` has none. Those
    /// upper bits do not belong to `base`'s `kq::used(kind)` bytes (they live in `store.apart`, copied to VRAM at load), so a
    /// sidecar worker must not write them into the live apart buffer.
    fn repack_matrix(&self, g: &Gguf, b: usize, e: usize, which: usize, base: *mut u8, more: *mut u8, buf: &mut Aligned, blocks: std::ops::Range<usize>) -> Result<(), String> {
        let name = &self.names[b * 3 + which];
        let t = g.tensor(name)?;
        let n = H * M;
        let (b0, b1) = (blocks.start, blocks.end);
        let d = g.read(t, e * n + b0 * 256, (b1 - b0) * 256, buf)?;
        let kind = self.kinds[b] as usize;
        if self.sort == Sort::Any {
            let ty = any::types(kind)[which];
            for (j, x) in d.chunks_exact(t.bytes_of(256)).enumerate() {
                let wi = (b0 + j) * 256;
                let at = any::seats(which, wi);
                let to = any::parts_of(base, kind, which);
                // the same as `run`: an expert's own format as it is held (Flash-Next's IQ2_S in IQ2_T), or rounded
                unsafe { if any::expert_own(t.ty) == ty { kq::put(t.ty, ty, x, to, wi / 256, |q| at[q]) } else { kq::store(ty, &kq::round(ty, numbers(t, x)[..].try_into().unwrap()), to, wi / 256, |q| at[q]) } };
            }
            return Ok(());
        }
        let ty = if which < 2 { kq::KINDS[kind].0 } else { kq::KINDS[kind].1 };
        let to = kq::parts_of(base, more, kind, which == 2);
        for (j, x) in d.chunks_exact(t.bytes_of(256)).enumerate() {
            let wi = (b0 + j) * 256;
            let block = if t.ty == ty { kq::read(ty, x) } else {
                // the draft head as other files have it: rounded, its guesses are all checked (as in `run`)
                kq::round(ty, numbers(t, x)[..].try_into().unwrap())
            };
            unsafe { kq::store(ty, &block, to, kq::pair(which, wi), |q| kq::seat(which, wi + q * 32)) };
        }
        Ok(())
    }
    /// Builds (or extends) the sidecar of repacked SSD experts: a cache in `dir`, keyed by the model files, its expert
    /// kinds and the blob layout (`sidecar_key`).
    /// Never fails the load: what does not fit or cannot be written is simply fetched as before. Several processes may
    /// share a cache folder: entries are append-only, the index is published atomically, and only the writer holds a lock
    /// while it extends the cache; readers need none.
    fn setup_sidecar(&mut self, g: &Gguf, skip: &[bool], threads: usize, dir: &std::path::Path) {
        let n = MOE * EXPERTS;
        let total = self.store.pieces[0] as usize;
        if total == 0 { eprintln!("  repack cache: not used ({} pieces per expert)", total); return; }
        let h = sidecar_key(&g.paths, &self.kinds, total, BLOB_LAYOUT, |k| self.blob_bytes(k) as u64);
        let dir = dir.join(format!("{h:016x}"));
        if let Err(e) = std::fs::create_dir_all(&dir) { eprintln!("  repack cache: cannot make {}: {e}; fetching by repacking each time", dir.display()); return; }
        let (ipath, dpath) = (dir.join("index.bin"), dir.join("data.bin"));
        let ssd_n = (0..n).filter(|&e| skip.get(e).copied().unwrap_or(false)).count();
        let covered = |offs: &[u64]| (0..n).filter(|&e| skip.get(e).copied().unwrap_or(false) && offs[e] != 0).count();
        let file_len = || std::fs::metadata(&dpath).map(|m| m.len()).unwrap_or(0);
        let mut offs = vec![0u64; n];
        read_cache_index(&ipath, n, &mut offs);
        validate_cache(|e| self.blob_bytes(self.kinds[e / EXPERTS] as usize) as u64, &mut offs, file_len());
        // A complete cache is used as it is, without a lock or any write: this also works in a folder that cannot be written.
        if ssd_n > 0 && covered(&offs) == ssd_n {
            match open_sidecar(&dpath) {
                Ok(file) => {
                    eprintln!("  repack cache: all {ssd_n} SSD experts have a copy in {}", dpath.display());
                    self.sidecar = Some(Sidecar::new(&dpath, offs, file));
                }
                Err(e) => eprintln!("  repack cache: cannot read {}: {e}; fetching by repacking each time", dpath.display()),
            }
            return;
        }
        // Something is missing: one process at a time extends the cache.
        let lock = match acquire_cache_lock(&dir) {
            Ok(l) => l,
            Err(e) => {
                eprintln!("  repack cache: cannot lock {}: {e}; using the {} of {ssd_n} experts that have a copy", dir.display(), covered(&offs));
                self.use_existing(&dpath, &offs);
                return;
            }
        };
        // Another process may have filled the cache while we waited.
        read_cache_index(&ipath, n, &mut offs);
        let mut data_len = file_len();
        let max_end = validate_cache(|e| self.blob_bytes(self.kinds[e / EXPERTS] as usize) as u64, &mut offs, data_len);
        let missing: Vec<usize> = (0..n).filter(|&e| skip.get(e).copied().unwrap_or(false) && offs[e] == 0).collect();
        if missing.is_empty() {
            eprintln!("  repack cache: all {ssd_n} SSD experts have a copy in {}", dpath.display());
            drop(lock);
            match open_sidecar(&dpath) {
                Ok(file) => self.sidecar = Some(Sidecar::new(&dpath, offs, file)),
                Err(e) => eprintln!("  repack cache: cannot read {}: {e}; fetching by repacking each time", dpath.display()),
            }
            return;
        }
        let file = match open_cache(&dpath) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("  repack cache: cannot open {}: {e}; using the {} of {ssd_n} experts that have a copy", dpath.display(), covered(&offs));
                drop(lock);
                self.use_existing(&dpath, &offs);
                return;
            }
        };
        if data_len > max_end { let _ = file.set_len(max_end); data_len = max_end; }
        let Some(avail) = free_bytes(&dir) else {
            eprintln!("  repack cache: cannot tell how much room {} has; using the {} of {ssd_n} experts that have a copy", dir.display(), covered(&offs));
            drop(lock);
            self.use_existing(&dpath, &offs);
            return;
        };
        let budget = avail.saturating_sub(8 << 30);
        let todo = plan_todo(&missing, |e| self.blob_bytes(self.kinds[e / EXPERTS] as usize) as u64, budget);
        if todo.len() < missing.len() { // the drive had no room for every missing expert
            if todo.is_empty() { eprintln!("  repack cache: no room for it (free {:.1} GiB); fetching by repacking each time", avail as f64 / (1u64 << 30) as f64); }
            else { eprintln!("  repack cache: room for {} of the {} missing experts only (free {:.1} GiB); the rest is repacked on each fetch", todo.len(), missing.len(), avail as f64 / (1u64 << 30) as f64); }
        }
        if !todo.is_empty() {
            let count = todo.len();
            let t0 = std::time::Instant::now();
            let workers = threads.max(1);
            let (next, err) = (std::sync::atomic::AtomicUsize::new(0), std::sync::Mutex::new(None::<String>));
            let (done, end_off) = (std::sync::atomic::AtomicUsize::new(0), std::sync::atomic::AtomicU64::new(data_len));
            let more = todo.iter().map(|&e| self.blob_bytes(self.kinds[e / EXPERTS] as usize) as u64).sum::<u64>();
            let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
            eprintln!("  repacking {count} SSD experts into {} (once; {:.1} GiB more, cache {:.1} GiB): a fetch is then a read, not a conversion", dpath.display(), gib(more), gib(data_len + more));
            let (tx, rx) = std::sync::mpsc::sync_channel::<(usize, Aligned, usize)>(workers * 2);
            let me = &*self;
            std::thread::scope(|sc| {
                for _ in 0..workers {
                    let tx = tx.clone();
                    let (next_r, todo_r, err_r) = (&next, &todo, &err);
                    sc.spawn(move || {
                        let work = || -> Result<(), String> {
                            let (g, mut rd, mut blob, mut more) = (g.twin()?, Aligned::new(), Aligned::new(), Aligned::new());
                            loop {
                                let i = next_r.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                let Some(&e) = todo_r.get(i) else { break; };
                                let b = e / EXPERTS;
                                let kind = me.kinds[b] as usize;
                                let pus = me.expert_bytes(kind);
                                let padded = me.blob_bytes(kind);
                                let apart = if me.mixed() { kq::apart(kind) } else { 0 };
                                if apart > 0 { more.reserve(apart); }
                                let more_ptr = if apart > 0 { more.slice().as_mut_ptr() } else { std::ptr::null_mut() };
                                blob.reserve(padded);
                                let base = blob.slice().as_mut_ptr();
                                for which in 0..3 { me.repack_matrix(&g, b, e % EXPERTS, which, base, more_ptr, &mut rd, 0..(H * M / 256))?; }
                                blob.slice()[pus..padded].fill(0);
                                tx.send((e, blob, padded)).map_err(|_| "repack cache: writer gone".to_string())?;
                                blob = Aligned::new();
                            }
                            Ok(())
                        };
                        if let Err(e) = work() { let mut er = err_r.lock().unwrap(); if er.is_none() { *er = Some(e); } }
                    });
                }
                drop(tx);
                let (offs_w, err_w, done_w, end_w) = (&mut offs, &err, &done, &end_off);
                let fw = &file;
                sc.spawn(move || {
                    let mut off = data_len;
                    for (e, mut blob, padded) in rx {
                        let data = &mut blob.slice()[..padded];
                        let mut pos = 0usize;
                        let mut r = Ok(());
                        while pos < padded {
                            match write_at(fw, &data[pos..], off + pos as u64) {
                                Ok(0) => { r = Err(std::io::Error::new(std::io::ErrorKind::WriteZero, "short write")); break; }
                                Ok(n) => pos += n,
                                Err(er) => { r = Err(er); break; }
                            }
                        }
                        if let Err(er) = r { let mut e = err_w.lock().unwrap(); if e.is_none() { *e = Some(format!("repack cache write: {er}")); } break; }
                        offs_w[e] = off + 1;
                        off += padded as u64;
                        let d = done_w.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                        if d % 2048 == 0 { eprintln!("  repack cache: {d}/{count} experts, {:.1} s", t0.elapsed().as_secs_f64()); }
                    }
                    end_w.store(off, std::sync::atomic::Ordering::Relaxed);
                });
            });
            let end = end_off.load(std::sync::atomic::Ordering::Relaxed);
            let done = done.load(std::sync::atomic::Ordering::Relaxed);
            if let Some(e) = err.into_inner().unwrap() {
                eprintln!("  repack cache: stopped after {done} of {count}: {e}; the rest is repacked on each fetch");
            }
            if let Err(e) = file.set_len(end) { eprintln!("  repack cache: cannot set the length of {}: {e}", dpath.display()); }
            if let Err(e) = file.sync_all() { eprintln!("  repack cache: cannot sync {}: {e}", dpath.display()); }
            // The data is synced before the index that names it is published. A lost rename only leaves the old index
            // behind: the next run then treats what was appended here as unused tail and repacks it.
            if let Err(e) = save_index(&ipath, &offs) {
                eprintln!("  repack cache: cannot save {}: {e}; the next run will repack what this one added", ipath.display());
            }
            eprintln!("  repack cache: {done} experts repacked in {:.1} s; {} of {ssd_n} SSD experts have a copy", t0.elapsed().as_secs_f64(), covered(&offs));
        } else {
            eprintln!("  repack cache: {} of {ssd_n} SSD experts have a copy in {}", covered(&offs), dpath.display());
        }
        drop(lock);
        if offs.iter().any(|&o| o != 0) {
            match open_sidecar(&dpath) {
                Ok(file) => self.sidecar = Some(Sidecar::new(&dpath, offs, file)),
                Err(e) => eprintln!("  repack cache: cannot read {}: {e}; fetching by repacking each time", dpath.display()),
            }
        }
    }
    /// Uses the cache entries that are already there, read-only and without a lock; missing ones are fetched from the file.
    fn use_existing(&mut self, dpath: &std::path::Path, offs: &[u64]) {
        if !offs.iter().any(|&o| o != 0) { return; }
        match open_sidecar(dpath) {
            Ok(file) => self.sidecar = Some(Sidecar::new(dpath, offs.to_vec(), file)),
            Err(e) => eprintln!("  repack cache: cannot read {}: {e}; fetching by repacking each time", dpath.display()),
        }
    }
    /// How many experts there are, the draft head's included.
    pub fn all(&self) -> usize { (MOE + self.draft.is_some() as usize) * EXPERTS }
}
/// What `Model::plan` found a place for.
struct Plan { blocks: Vec<Block>, ple: Ple, head_mix: Mix, head: Mat, rot: Ptr }
impl Draft {
    fn load(g: &Gguf, threads: usize, (four, nv, iq): (bool, bool, bool), sort: Sort, kinds: &mut Vec<u16>) -> Result<(Draft, usize, Vec<Job>), String> {
        let b = BLOCKS;
        let n = |s: &str| format!("blk.{b}.{s}.weight");
        let mut l = Loader::new(g, false, (four, nv, iq), sort, false);
        l.kinds = std::mem::take(kinds);
        let mut d = Draft {
            ne: l.floats(&n("nextn.enorm"), H)?, nh: l.floats(&n("nextn.hnorm"), WIDE)?, join: l.stack(&[(n("nextn.eh_proj"), H)], 2 * H)?,
            amix: l.mix(&n("hc_attn_norm"), &n("hc_attn_down_inject"), &n("hc_attn_up"), true)?,
            // it looks back on a window of fixed length, so its indexer stays unused
            attn: Attn { layer: 0, idx: Mat::default(), rest: Default::default(), proj: l.stack(&[(n("attn_q"), AH * 512), (n("attn_k"), 512), (n("attn_v"), 512)], H)?, out: l.stack(&[(n("attn_output"), H)], AH * 256)?, nq: l.floats(&n("attn_q_norm"), 256)?, nk: l.floats(&n("attn_k_norm"), 256)?, niq: 0, nik: 0 },
            fmix: l.mix(&n("hc_ffn_norm"), &n("hc_ffn_down_inject"), &n("hc_ffn_up"), true)?, moe: l.moe(b)?,
            head_mix: l.mix(&n("nextn.hc_head_norm"), &n("nextn.hc_head_down"), &n("nextn.hc_head_up"), false)?,
        };
        l.experts(b)?;
        let (scales, later) = l.run(threads, std::ptr::null_mut(), std::ptr::null_mut())?;
        for m in [&mut d.amix.down, &mut d.amix.up, &mut d.fmix.down, &mut d.fmix.up, &mut d.head_mix.down, &mut d.head_mix.up, &mut d.moe.router, &mut d.moe.s1, &mut d.moe.s2] { if m.half() { m.scale = scales[m.scale as usize]; } }
        *kinds = l.kinds;
        Ok((d, l.v.total, later))
    }
}
impl Loader<'_> {
    fn moe(&mut self, b: usize) -> Result<Moe, String> {
        let n = |s: &str| format!("blk.{b}.{s}.weight");
        let kind = if self.four || self.iq { self.kind(b)? } else { 0 };
        if self.sort == Sort::Any {
            let (s1, s2) = self.shared(&n("ffn_gate_shexp"), &n("ffn_up_shexp"), &n("ffn_down_shexp"))?;
            return Ok(Moe { router: self.half(&[(n("ffn_gate_inp"), EXPERTS, Order::Plain)], H)?, gate: self.floats(&n("ffn_gate_inp_shexp"), H)?, s1, s2, kind: kind as i32 });
        }
        let apart = if self.four { EXPERTS * kq::apart(kind as usize) } else { 0 };
        Ok(Moe {
            router: self.half(&[(n("ffn_gate_inp"), EXPERTS, Order::Plain)], H)?, gate: self.floats(&n("ffn_gate_inp_shexp"), H)?,
            s1: self.pair(&n("ffn_gate_shexp"), &n("ffn_up_shexp"))?, s2: if self.four || self.nv || self.iq { self.stack_and(&[(n("ffn_down_shexp"), H)], M, apart)? } else { self.half(&[(n("ffn_down_shexp"), H, Order::Plain)], M)? },
            kind: if self.four { self.sort.number(kind as usize) } else { kind as i32 },
        })
    }
    /// `Sort::Any`: a shared expert's three matrices, each whole and in its own format. Gate and up are one `Mat`; the kernels get the
    /// formats in place of the factors.
    fn shared(&mut self, gate: &str, up: &str, down: &str) -> Result<(Mat, Mat), String> {
        let ty = |name: &str| self.g.tensor(name).and_then(|t| if any::takes(t.ty) && (t.dims[0] % 256 == 0 || any::short(any::own(t.ty))) || matches!(t.ty, gguf::F16 | gguf::BF16) { Ok(any::own(t.ty)) } else if self.rounds(t) { Ok(gguf::Q8_0) } else { Err(format!("{name}: type {} is not supported", t.ty)) });
        let (g, u, d) = (ty(gate)?, ty(up)?, ty(down)?);
        let first = any::size(g, any::N);
        let w = self.v.get(first + any::size(u, any::N));
        self.rows_to(&[(gate.into(), M)], H, g, w)?;
        self.rows_to(&[(up.into(), M)], H, u, w + first as Ptr)?;
        let s2 = self.rows(&[(down.into(), H)], M, d)?;
        Ok((Mat { w, s: 0, k: H, n: 2 * M, scale: f32::from_bits(g | u << 5), k6: false, kq: g }, Mat { scale: f32::from_bits(d), ..s2 }))
    }
    /// The matrix that a mixer's result goes through.
    fn out(&mut self, name: &str, k: usize) -> Result<Mat, String> { let p = [(name.to_string(), H)]; if self.sort == Sort::Any { let [m] = self.several(&p, k)?; Ok(m) } else { self.dense(&p, k) } }
    /// Which of kq::KINDS the experts of block `b` are; with i-quants, their iq::kind; in a file of any formats, their any::kind.
    fn kind(&self, b: usize) -> Result<u16, String> {
        if self.iq {
            let t = |t: &str| self.g.tensor(&format!("blk.{b}.ffn_{t}_exps.weight"));
            let (g, u, d) = (t("gate")?, t("up")?, t("down")?);
            // gate and up are one matrix here
            if form(g) != form(u) { return Err(format!("block {b}: the experts' gate and up are of types {} and {}, whose indices are read differently", g.ty, u.ty)); }
            return Ok(iq::kind(form(g), form(d)) as u16);
        }
        let ty = |t: &str| self.g.tensor(&format!("blk.{b}.ffn_{t}_exps.weight")).map(|t| t.ty);
        let (g, u, d) = (ty("gate")?, ty("up")?, ty("down")?);
        let round = |k: Option<usize>| k.or_else(|| if b == BLOCKS { nearest(self.sort, [g, u, d]) } else { None }).map(|k| k as u16);
        if self.sort == Sort::Any {
            let own = |t: u32| if b == BLOCKS && !any::takes(t) && known(t) { any::ROUGH } else { any::expert_own(t) };
            return any::kind([own(g), own(u), own(d)]).map(|k| k as u16).ok_or_else(|| format!("block {b}: experts of types {g}, {u}, {d}: only {:?}, {}, {}, {}, {} and {} are supported", any::ALL, gguf::Q2_0, gguf::IQ1_S, gguf::IQ1_M, gguf::IQ2_XXS, gguf::IQ2_XS));
        }
        if NEXT {
            if b == BLOCKS && ([g, u, d] == [gguf::Q8_0; 3] || [g, u, d] == [gguf::Q4_0; 3]) { return Ok(kq::NEXT as u16); } // see `run`: rounded into this kind
            return round(Sort::Next.find(g, d).filter(|_| g == u)).ok_or_else(|| format!("block {b}: experts of types {g}, {u}, {d}. Not a file like UD-Q4_K_XL"));
        }
        // a draft head may be of another sort
        round(self.sort.find(g, d).filter(|_| g == u))
            .ok_or_else(|| format!("block {b}: experts of types {g}, {u}, {d}. Of the 3- and 4-bit files only UD-Q3_K_XL, UD-Q4_K_XL and those with experts in Q4_K, Q6_K and Q8_0 are supported, with gate and up of the same type"))
    }
    fn experts(&mut self, b: usize) -> Result<(), String> {
        let kind = if self.four || self.iq { self.kind(b)? } else { 0 };
        self.kinds.push(kind);
        for (which, t) in ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"].iter().enumerate() {
            let name = format!("blk.{b}.{t}.weight");
            let x = self.g.tensor(&name)?;
            if self.iq {
                // the draft head may be that of a file of another kind: `run` rounds its experts
                let dims = if which < 2 { [H, M, EXPERTS] } else { [M, H, EXPERTS] };
                if !(iq::form(x.ty).is_some() || b == BLOCKS && known(x.ty)) || x.dims != dims { return Err(format!("{name}: expected experts in i-quants {dims:?}, found type {} {:?}", x.ty, x.dims)); }
            } else if self.nv {
                // the draft head may be that of a file of another kind: `run` rounds its experts to NVFP4
                let dims = if which < 2 { [H, M, EXPERTS] } else { [M, H, EXPERTS] };
                if !(x.ty == gguf::NVFP4 || b == BLOCKS && known(x.ty)) || x.dims != dims { return Err(format!("{name}: expected NVFP4 experts {dims:?}, found type {} {:?}", x.ty, x.dims)); }
                let scale = name.replace(".weight", ".scale");
                if x.ty == gguf::NVFP4 && self.g.tensor(&scale)?.count() != EXPERTS { return Err(format!("{scale}: expected one factor per expert")); }
            } else if !self.four && x.ty != gguf::Q8_0 && !(b == BLOCKS && known(x.ty)) || x.count() != H * M * EXPERTS { return Err(format!("{name}: expected Q8_0 experts")); }
            for e0 in (0..EXPERTS).step_by(8) { self.jobs.push(Job::Experts { name: name.clone(), b, e0, e1: e0 + 8, which }); }
        }
        Ok(())
    }
    /// The shared expert's gate and up, laid out like a routed expert's.
    fn pair(&mut self, gate: &str, up: &str) -> Result<Mat, String> {
        if self.four || self.nv || self.iq {
            for name in [gate, up] { let t = self.g.tensor(name)?; if !self.rounds(t) || t.dims != [H, M] { return Err(format!("{name}: expected Q8_0 {H} x {M}, found type {} {:?}", t.ty, t.dims)); } }
            let w = self.v.get(2 * M * H / 32 * 34);
            let to = Mat { w, s: w + (2 * M * H) as Ptr, k: H, n: 2 * M, scale: 1.0, k6: false, kq: 0 };
            self.jobs.push(Job::Pair { gate: gate.into(), up: up.into(), to });
            return Ok(to);
        }
        self.half(&[(gate.into(), M, Order::Pair(0)), (up.into(), M, Order::Pair(1))], H)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ple_types_by_build() {
        for (four, nv, native, native_kind) in [(true, false, gguf::IQ4_NL, PleKind::Native), (false, false, gguf::Q8_0, PleKind::Native), (false, true, gguf::F8, PleKind::Native)] {
            assert_eq!(ple_ty_ok(native, four, nv).unwrap(), native_kind);
            assert_eq!(ple_ty_ok(gguf::Q8_0, four, nv).unwrap(), if native == gguf::Q8_0 { PleKind::Native } else { PleKind::Q8 });
            assert_eq!(ple_ty_ok(gguf::BF16, four, nv).unwrap(), PleKind::Bf16);
            for bad in [7u32, gguf::F16, gguf::F32, gguf::Q4_K, gguf::NVFP4] {
                let e = ple_ty_ok(bad, four, nv).unwrap_err();
                assert!(e.contains("allowed types") && e.contains("Q8_0") && e.contains("BF16"), "{e}");
            }
        }
    }

    #[test]
    fn ple_table_rows_accept_the_kernel_bound() {
        let file = |dims: Vec<usize>| Gguf::listed(vec![
            Tensor { name: "blk.0.ffn_gate_exps.weight".into(), ty: gguf::Q4_K, dims: vec![H, M, EXPERTS], file: 0, off: 0 },
            Tensor { name: "blk.0.ffn_down_exps.weight".into(), ty: gguf::Q4_K, dims: vec![M, H, EXPERTS], file: 0, off: 0 },
            Tensor { name: "per_layer_token_embd.weight".into(), ty: gguf::IQ4_NL, dims, file: 0, off: 0 },
        ]);
        assert!(Model::few(&file(vec![PLE_W, PLE_KERNEL_ROWS])).is_ok());
        let extra = file(vec![PLE_W, PLE_KERNEL_ROWS + 498]); // the HF engram file has trailing rows the kernels never read
        assert_eq!(ple_rows(extra.tensor("per_layer_token_embd.weight").unwrap()).unwrap(), PLE_KERNEL_ROWS + 498);
        assert!(Model::few(&extra).is_ok());
        assert!(Model::few(&file(vec![PLE_W, PLE_KERNEL_ROWS - 1])).is_err());
        assert!(Model::few(&file(vec![PLE_W])).is_err());
    }

    #[test]
    fn way_reports_a_short_table_as_dimensions() {
        let file = Gguf::listed(vec![
            Tensor { name: "blk.0.ffn_gate_exps.weight".into(), ty: gguf::Q4_K, dims: vec![H, M, EXPERTS], file: 0, off: 0 },
            Tensor { name: "blk.0.ffn_down_exps.weight".into(), ty: gguf::Q4_K, dims: vec![M, H, EXPERTS], file: 0, off: 0 },
            Tensor { name: "per_layer_token_embd.weight".into(), ty: gguf::IQ4_NL, dims: vec![PLE_W, PLE_KERNEL_ROWS - 1], file: 0, off: 0 },
        ]);
        let e = Model::way(&file).unwrap_err();
        assert!(e.contains("expected"), "{e}");
        assert!(e.contains(&format!("at least {PLE_KERNEL_ROWS}")), "{e}");
        assert!(!e.contains("is not supported"), "{e}");
    }

    #[test]
    fn ple_table_bytes() {
        let mut from = 0;
        for (&size, &start) in PLE_SIZE.iter().zip(PLE_FROM.iter()) {
            assert_eq!(from, start as usize);
            from += size as usize;
        }
        assert_eq!(PLE_KERNEL_ROWS, from);
        let t = |ty| gguf::Tensor { name: "per_layer_token_embd.weight".into(), ty, dims: vec![PLE_W, PLE_KERNEL_ROWS], file: 0, off: 0 };
        let row = |ty| t(ty).bytes_of(PLE_W);
        if NEXT { assert_eq!((row(gguf::IQ4_NL), t(gguf::IQ4_NL).bytes_of(PLE_W * PLE_KERNEL_ROWS)), (90, 28_800_130_140)); return; }
        assert_eq!((row(gguf::F8), row(gguf::IQ4_NL), row(gguf::Q8_0), row(gguf::BF16)), (128, 72, 136, 256));
        let total = |ty| { let t = t(ty); t.bytes_of(t.count()) };
        assert_eq!((total(gguf::F8), total(gguf::IQ4_NL), total(gguf::Q8_0), total(gguf::BF16)), (20_480_395_008, 11_520_222_192, 21_760_419_696, 40_960_790_016));
    }
    #[test]
    fn sidecar_parts_cover_a_blob_once() {
        for blob in [4096usize, 4 * 4096, 5 * 4096, 225 * 4096] {
            let mut seen = vec![false; blob];
            for w in 0..3 {
                let (bo, n) = part_span(blob, w, 3);
                assert!(bo % 4096 == 0 && n % 4096 == 0);
                for x in &mut seen[bo..bo + n] { assert!(!*x); *x = true; }
            }
            assert!(seen.into_iter().all(|x| x));
        }
    }
    #[test]
    fn sidecar_index_round_trip() {
        let tag = if NEXT { "flash" } else { "qwen4" };
        let d = std::env::temp_dir().join(format!("pyroclast-sidecar-idx-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d); std::fs::create_dir_all(&d).unwrap();
        let p = d.join("index.bin");
        let n = 3;
        let mut ix = Vec::new();
        ix.extend_from_slice(CACHE_MAGIC);
        ix.extend_from_slice(&(n as u64).to_le_bytes());
        for e in 0..n { ix.extend_from_slice(&(e as u64 * 4096 + 1).to_le_bytes()); }
        std::fs::write(&p, &ix).unwrap();
        let mut offs = vec![9u64; n];
        read_cache_index(&p, n, &mut offs);
        assert_eq!(offs, vec![1, 4097, 8193]);
        assert_eq!(ix.len(), 16 + n * 8);
        let mut bad = ix; bad[0] = b'X';
        std::fs::write(&p, &bad).unwrap();
        read_cache_index(&p, n, &mut offs);
        assert_eq!(offs, vec![0; n]);
        let _ = std::fs::remove_dir_all(&d);
    }
    #[test]
    fn sidecar_cache_lock_excludes_a_second_writer() {
        let tag = if NEXT { "flash" } else { "qwen4" };
        let d = std::env::temp_dir().join(format!("pyroclast-sidecar-lock-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d); std::fs::create_dir_all(&d).unwrap();
        let l = acquire_cache_lock(&d).unwrap();
        let f = std::fs::OpenOptions::new().read(true).write(true).open(d.join("lock")).unwrap();
        assert!(lock_file(&f, false).is_err());
        drop(l);
        assert!(lock_file(&f, false).is_ok());
        drop(f);
        let _ = std::fs::remove_dir_all(&d);
    }
    #[test]
    fn sidecar_validation_drops_bad_entries_and_ends_at_the_last_good_one() {
        let blob = 8192u64;
        // expert 0 at 0 (good), 1 at 100 (unaligned), 2 at 8192 (good), 3 at 16384 (runs past the 20480-byte file), 4 none
        let mut offs = vec![1, 101, 8192 + 1, 16384 + 1, 0];
        let end = validate_cache(|_| blob, &mut offs, 20480);
        assert_eq!(offs, vec![1, 0, 8192 + 1, 0, 0]);
        assert_eq!(end, 16384);
        // nothing valid: the caller may truncate the data to 0 and start over
        let mut offs = vec![4096 + 1];
        assert_eq!(validate_cache(|_| blob, &mut offs, 4096), 0);
    }
    #[test]
    fn sidecar_todo_fills_the_budget_in_order() {
        let missing = [1, 2, 3];
        let blob = |e: usize| e as u64 * 100;
        assert_eq!(plan_todo(&missing, blob, 300), vec![1, 2]); // 100 + 200: the third does not fit
        assert_eq!(plan_todo(&missing, blob, 1000), vec![1, 2, 3]);
        assert_eq!(plan_todo(&missing, blob, 0), Vec::<usize>::new());
        assert_eq!(plan_todo(&[2, 1], blob, 150), Vec::<usize>::new()); // stops at the first that does not fit
    }
    #[test]
    fn sidecar_part_read_drops_an_unreadable_entry() {
        let tag = if NEXT { "flash" } else { "qwen4" };
        let d = std::env::temp_dir().join(format!("pyroclast-sidecar-part-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d); std::fs::create_dir_all(&d).unwrap();
        let p = d.join("data.bin");
        let blob = 8 * 4096;
        let a: Vec<u8> = (0..blob).map(|i| (i % 251) as u8).collect();
        let f = std::fs::OpenOptions::new().read(true).write(true).create(true).open(&p).unwrap();
        write_at(&f, &a, 0).unwrap();
        // entry 0 is intact; entry 1 points past the end of the file
        let offs = vec![1u64, 2 * blob as u64 + 1];
        let file = std::fs::File::open(&p).unwrap();
        let sc = Sidecar::new(&p, offs, file);
        let (bo, n) = part_span(blob, 1, 3);
        let mut dst = vec![0u8; n];
        assert!(read_sidecar_part(&sc, 0, 1, blob, 3, 1, &mut dst));
        assert_eq!(dst, &a[bo..bo + n]);
        let mut bad = vec![0u8; n];
        assert!(!read_sidecar_part(&sc, 1, 2 * blob as u64 + 1, blob, 3, 0, &mut bad), "a part past the end of the file must fail");
        let o = sc.offs[1].load(Relaxed);
        assert_eq!(o, 0, "the unreadable entry is dropped for the run");
        assert!(!read_sidecar_part(&sc, 1, o, blob, 3, 1, &mut vec![0u8; n]), "a dropped entry reads nothing more");
        let _ = std::fs::remove_dir_all(&d);
    }
    #[test]
    fn sidecar_key_tells_same_length_files_apart() {
        let tag = if NEXT { "flash" } else { "qwen4" };
        let d = std::env::temp_dir().join(format!("pyroclast-sidecar-key-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d); std::fs::create_dir_all(&d).unwrap();
        let kinds = vec![0u16; MOE];
        let key = |p: &std::path::Path| sidecar_key(&[p.to_path_buf()], &kinds, 3, BLOB_LAYOUT, |_| 8192);
        let (p1, p2) = (d.join("a.gguf"), d.join("b.gguf"));
        std::fs::write(&p1, vec![0x11u8; 8192]).unwrap();
        std::fs::write(&p2, vec![0x11u8; 8192]).unwrap();
        let first = key(&p1);
        assert_eq!(first, key(&p1), "the same file gives the same key");
        assert_ne!(first, key(&p2), "the same bytes under another name are another cache");
        std::fs::write(&p1, vec![0x22u8; 8192]).unwrap(); // same length, other bytes
        assert_ne!(first, key(&p1), "a file replaced with the same length must not reuse the cache");
        // Same length, same first and last page, same time: only a page in the middle differs (another finetune of one
        // size, say). The key still tells them apart.
        let n = 128 * 4096;
        let mut a = vec![0x33u8; n];
        std::fs::write(&p1, &a).unwrap();
        a[60 * 4096] = 0x44; // one byte in a middle page (one the sampling reads)
        std::fs::write(&p2, &a).unwrap();
        let (x, y) = (std::fs::read(&p1).unwrap(), std::fs::read(&p2).unwrap());
        assert_eq!((&x[..4096], &x[n - 4096..]), (&y[..4096], &y[n - 4096..]), "the test needs the same ends");
        let when = std::fs::metadata(&p1).unwrap().modified().unwrap();
        std::fs::OpenOptions::new().write(true).open(&p2).unwrap().set_modified(when).unwrap();
        assert_ne!(key(&p1), key(&p2), "a difference in the middle must give another cache even with the same ends and time");
        // The blob layout and the bytes of a copy are part of the key too: a build that changes either makes another cache.
        let k = |layout: u64, blob: u64| sidecar_key(&[p1.clone()], &kinds, 3, layout, |_| blob);
        assert_ne!(k(BLOB_LAYOUT, 8192), k(BLOB_LAYOUT + 1, 8192), "another layout must give another cache");
        assert_ne!(k(BLOB_LAYOUT, 8192), k(BLOB_LAYOUT, 12288), "another copy size must give another cache");
        let _ = std::fs::remove_dir_all(&d);
    }
    #[test]
    fn sidecar_second_writer_waits_for_the_lock() {
        let tag = if NEXT { "flash" } else { "qwen4" };
        let d = std::env::temp_dir().join(format!("pyroclast-sidecar-wait-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d); std::fs::create_dir_all(&d).unwrap();
        let lock = acquire_cache_lock(&d).unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let d2 = d.clone();
        let t = std::thread::spawn(move || {
            let l = acquire_cache_lock(&d2).unwrap();
            tx.send(()).unwrap();
            drop(l);
        });
        assert!(rx.recv_timeout(std::time::Duration::from_millis(300)).is_err(), "the second writer got the lock while the first held it");
        drop(lock);
        rx.recv_timeout(std::time::Duration::from_secs(10)).expect("the second writer got the lock after it was released");
        t.join().unwrap();
        let _ = std::fs::remove_dir_all(&d);
    }
    /// SURVEY: a text file with the tensors of many files. Says for each which way it would be loaded, or why not.
    #[test] #[ignore] fn survey() {
        if NEXT { return; }
        let all = std::fs::read_to_string(std::env::var("SURVEY").unwrap()).unwrap();
        for f in all.split("= ").filter(|f| !f.is_empty()) {
            let mut l = f.lines();
            let name = l.next().unwrap();
            let mut g = Gguf::listed(l.map(|l| { let x: Vec<&str> = l.split(' ').collect(); Tensor { name: x[0].into(), ty: x[1].parse().unwrap(), dims: x[2].split(',').map(|d| d.parse().unwrap()).collect(), file: 0, off: 0 } }).collect());
            let alone = g.tensors.contains_key("per_layer_token_embd.weight");
            if !alone { g.tensors.insert("per_layer_token_embd.weight".into(), Tensor { name: "per_layer_token_embd.weight".into(), ty: gguf::IQ4_NL, dims: vec![PLE_W, PLE_KERNEL_ROWS], file: 0, off: 0 }); }
            println!("{}{} | {name}", if alone { "" } else { "with a table from elsewhere: " }, match Model::way(&g) { Ok((f, s)) => if f.0 { format!("{s:?}") } else if f.1 { "NVFP4".into() } else if f.2 { "i-quants".into() } else { "8-bit".into() }, Err(e) => format!("NO: {e}") });
        }
    }
}

