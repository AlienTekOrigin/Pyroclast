// GGUF v3 reader: metadata, the tensor directory across shards, and unbuffered reads (the model is bigger than the page
// cache can usefully hold next to the page-locked experts).
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
#[cfg(windows)]
use std::os::windows::fs::{FileExt, OpenOptionsExt};
#[cfg(not(windows))]
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

/// Positioned read: Windows' `seek_read`, Linux's `read_at`.
#[cfg(windows)]
pub fn pread(f: &File, buf: &mut [u8], off: u64) -> std::io::Result<usize> { f.seek_read(buf, off) }
#[cfg(not(windows))]
pub fn pread(f: &File, buf: &mut [u8], off: u64) -> std::io::Result<usize> { f.read_at(buf, off) }
/// Opens a file for reads that go past the page cache, of whole pages into whole pages.
#[cfg(windows)]
pub fn open_raw(p: &Path) -> std::io::Result<File> { OpenOptions::new().read(true).custom_flags(0x2000_0000).open(p) } // FILE_FLAG_NO_BUFFERING
/// 0x4000 = O_DIRECT, Linux's unbuffered flag; the page cache takes over on filesystems that refuse it.
#[cfg(not(windows))]
pub fn open_raw(p: &Path) -> std::io::Result<File> { OpenOptions::new().read(true).custom_flags(0x4000).open(p).or_else(|_| File::open(p)) }

#[derive(Debug, Clone)]
#[allow(dead_code)] // float lists are read past, never used
pub enum Value { Int(i64), Float(f64), Str(Vec<u8>), Strs(Vec<Vec<u8>>), Ints(Vec<i64>), Floats(Vec<f64>) }

#[derive(Debug, Clone)]
pub struct Tensor { pub name: String, pub ty: u32, pub dims: Vec<usize>, pub file: usize, pub off: u64 }
pub const F32: u32 = 0;
pub const F16: u32 = 1;
pub const Q4_0: u32 = 2;
pub const Q8_0: u32 = 8;
pub const Q4_K: u32 = 12;
pub const Q5_K: u32 = 13;
pub const Q6_K: u32 = 14;
pub const IQ4_NL: u32 = 20;
pub const BF16: u32 = 30;
pub const MXFP4: u32 = 39;
pub const NVFP4: u32 = 40; // 64 weights: four scales, then 4 bits each
pub const F8: u32 = 43; // FP8 (E4M3), a byte per number

impl Tensor {
    pub fn count(&self) -> usize { self.dims.iter().product() }
    /// Bytes of `n` consecutive elements (a multiple of the block size).
    pub fn bytes_of(&self, n: usize) -> usize {
        match self.ty { F32 => n * 4, F16 | BF16 => n * 2, Q8_0 => n / 32 * 34, MXFP4 => n / 32 * 17, NVFP4 => n / 64 * 36, F8 => n, Q4_K => n / 256 * 144, Q5_K => n / 256 * 176, Q6_K => n / 256 * 210, Q4_0 | IQ4_NL => n / 32 * 18, t => panic!("{}: tensor type {t} is not supported", self.name) }
    }
}

pub struct Gguf { pub meta: HashMap<String, Value>, pub tensors: HashMap<String, Tensor>, files: Vec<File>, pub paths: Vec<PathBuf>, pub dir: PathBuf }

/// Reads the header, past the page cache like everything else: as long as Windows has anything of a file in its cache, it does unbuffered
/// reads of that file one after another. That lasted for up to two seconds, with a fiftieth of the drive's small reads.
struct Rd<'a> { f: &'a File, buf: Aligned, from: u64, have: usize, at: usize }
impl Rd<'_> {
    const PIECE: usize = 1 << 20;
    fn new(f: &File) -> Rd<'_> { let mut buf = Aligned::new(); buf.reserve(Self::PIECE); Rd { f, buf, from: 0, have: 0, at: 0 } }
    fn position(&self) -> u64 { self.from + self.at as u64 }
    fn bytes(&mut self, n: usize) -> Result<Vec<u8>, String> {
        let mut b = Vec::with_capacity(n);
        while b.len() < n {
            if self.at == self.have {
                if self.have % 4096 != 0 { return Err("GGUF header: the file ends in it".into()); } // only the end of a file cuts a page short
                (self.from, self.at) = (self.from + self.have as u64, 0);
                self.have = pread(self.f, &mut self.buf.slice()[..Self::PIECE], self.from).map_err(|e| format!("GGUF header: {e}"))?;
                if self.have == 0 { return Err("GGUF header: the file ends in it".into()); }
            }
            let k = (n - b.len()).min(self.have - self.at);
            b.extend_from_slice(&self.buf.slice()[self.at..self.at + k]);
            self.at += k;
        }
        Ok(b)
    }
    fn u32(&mut self) -> Result<u32, String> { Ok(u32::from_le_bytes(self.bytes(4)?.try_into().unwrap())) }
    fn u64(&mut self) -> Result<u64, String> { Ok(u64::from_le_bytes(self.bytes(8)?.try_into().unwrap())) }
    fn str(&mut self) -> Result<Vec<u8>, String> {
        let n = self.u64()?;
        if n > 1 << 28 { return Err("GGUF header: string too long".into()); }
        self.bytes(n as usize)
    }
    fn scalar(&mut self, t: u32) -> Result<Value, String> {
        Ok(match t {
            0 | 7 => Value::Int(self.bytes(1)?[0] as i64),
            1 => Value::Int(self.bytes(1)?[0] as i8 as i64),
            2 => Value::Int(u16::from_le_bytes(self.bytes(2)?.try_into().unwrap()) as i64),
            3 => Value::Int(i16::from_le_bytes(self.bytes(2)?.try_into().unwrap()) as i64),
            4 => Value::Int(self.u32()? as i64),
            5 => Value::Int(self.u32()? as i32 as i64),
            6 => Value::Float(f32::from_bits(self.u32()?) as f64),
            8 => Value::Str(self.str()?),
            10 | 11 => Value::Int(self.u64()? as i64),
            12 => Value::Float(f64::from_bits(self.u64()?)),
            _ => return Err(format!("GGUF header: value type {t}")),
        })
    }
    fn value(&mut self, t: u32) -> Result<Value, String> {
        if t != 9 { return self.scalar(t); }
        let et = self.u32()?;
        let n = self.u64()? as usize;
        let (mut s, mut i, mut f) = (vec![], vec![], vec![]);
        for _ in 0..n {
            match self.scalar(et)? { Value::Str(x) => s.push(x), Value::Int(x) => i.push(x), Value::Float(x) => f.push(x), _ => {} }
        }
        Ok(if et == 8 { Value::Strs(s) } else if !f.is_empty() { Value::Floats(f) } else { Value::Ints(i) })
    }
}

/// The first shard of a model given a .gguf file or a folder.
fn shards(path: &Path) -> Result<Vec<PathBuf>, String> {
    let dir = if path.is_dir() { path } else { path.parent().unwrap_or(Path::new(".")) };
    if path.is_file() && !path.to_string_lossy().contains("-of-") { return Ok(vec![path.into()]); }
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?
        .filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "gguf")).collect();
    if path.is_file() {
        let n = path.file_name().unwrap().to_string_lossy().into_owned();
        let stem = n[..n.find("-of-").unwrap() - 5].to_string();
        v.retain(|p| p.file_name().unwrap().to_string_lossy().starts_with(&stem));
    }
    v.sort();
    if v.is_empty() { Err(format!("no .gguf file in {}", dir.display())) } else { Ok(v) }
}

impl Gguf {
    pub fn open(path: &Path) -> Result<Gguf, String> {
        let list = shards(path)?;
        let mut g = Gguf { meta: HashMap::new(), tensors: HashMap::new(), files: vec![], paths: list.clone(), dir: list[0].parent().unwrap().into() };
        for (fi, p) in list.iter().enumerate() {
            let f = open_raw(p).map_err(|e| format!("{}: {e}", p.display()))?;
            let size = f.metadata().map_err(|e| e.to_string())?.len();
            let mut r = Rd::new(&f);
            if r.bytes(4)? != b"GGUF" || r.u32()? != 3 { return Err(format!("{}: not a GGUF v3 file", p.display())); }
            let (nt, nk) = (r.u64()?, r.u64()?);
            for _ in 0..nk {
                let k = String::from_utf8_lossy(&r.str()?).into_owned();
                let t = r.u32()?;
                let v = r.value(t)?;
                g.meta.entry(k).or_insert(v);
            }
            let mut v = vec![];
            for _ in 0..nt {
                let name = String::from_utf8_lossy(&r.str()?).into_owned();
                let nd = r.u32()?;
                let dims = (0..nd).map(|_| r.u64().map(|x| x as usize)).collect::<Result<Vec<_>, _>>()?;
                let (ty, off) = (r.u32()?, r.u64()?);
                v.push(Tensor { name, ty, dims, file: fi, off });
            }
            let base = r.position().next_multiple_of(32);
            for mut t in v {
                t.off += base;
                if t.off + t.bytes_of(t.count()) as u64 > size { return Err(format!("{}: {} is cut off (incomplete download?)", p.display(), t.name)); }
                g.tensors.insert(t.name.clone(), t);
            }
            g.files.push(f);
        }
        Ok(g)
    }
    pub fn int(&self, k: &str) -> Option<i64> { match self.meta.get(k) { Some(Value::Int(i)) => Some(*i), _ => None } }
    pub fn tensor(&self, name: &str) -> Result<&Tensor, String> { self.tensors.get(name).ok_or_else(|| format!("the model has no tensor {name}")) }

    /// Reads elements [first, first + n) of a tensor; the returned slice lives in `buf`.
    pub fn read<'a>(&self, t: &Tensor, first: usize, n: usize, buf: &'a mut Aligned) -> Result<&'a [u8], String> {
        let (off, len) = (t.off + t.bytes_of(first) as u64, t.bytes_of(n));
        let a = off & !4095;
        let skip = (off - a) as usize;
        let want = (skip + len).next_multiple_of(4096);
        buf.reserve(want);
        let mut got = 0;
        while got < skip + len {
            let r = pread(&self.files[t.file], &mut buf.slice()[got..want], a + got as u64).map_err(|e| format!("reading {}: {e}", t.name))?;
            if r == 0 { return Err(format!("reading {}: unexpected end of file", t.name)); }
            got += r;
        }
        Ok(&buf.slice()[skip..skip + len])
    }
    /// A small tensor as f32 (F32, F16 or BF16).
    pub fn floats(&self, name: &str) -> Result<Vec<f32>, String> {
        let t = self.tensor(name)?;
        let mut b = Aligned::new();
        let d = self.read(t, 0, t.count(), &mut b)?;
        Ok(match t.ty {
            F32 => d.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            F16 => d.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes(c.try_into().unwrap()))).collect(),
            BF16 => d.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes(c.try_into().unwrap()))).collect(),
            t => return Err(format!("{name}: expected floats, found type {t}")),
        })
    }
}

pub fn f16_to_f32(h: u16) -> f32 {
    use std::arch::x86_64::*;
    unsafe { _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32))) }
}
pub fn f32_to_f16(x: f32) -> u16 {
    use std::arch::x86_64::*;
    unsafe { _mm_extract_epi16::<0>(_mm_cvtps_ph::<0>(_mm_set_ss(x))) as u16 }
}
/// BF16 is the top half of an f32; widening it is a shift.
pub fn bf16_to_f32(b: u16) -> f32 { f32::from_bits((b as u32) << 16) }

/// A 4096-byte aligned, growable byte buffer.
pub struct Aligned { p: *mut u8, n: usize }
unsafe impl Send for Aligned {}
impl Aligned {
    pub fn new() -> Aligned { Aligned { p: std::ptr::null_mut(), n: 0 } }
    pub fn reserve(&mut self, n: usize) {
        if n <= self.n { return; }
        unsafe {
            self.release();
            let l = std::alloc::Layout::from_size_align(n, 4096).unwrap();
            self.p = std::alloc::alloc_zeroed(l);
            if self.p.is_null() { std::alloc::handle_alloc_error(l); }
        }
        self.n = n;
    }
    pub fn slice(&mut self) -> &mut [u8] { unsafe { std::slice::from_raw_parts_mut(self.p, self.n) } }
    unsafe fn release(&mut self) {
        if self.n > 0 { std::alloc::dealloc(self.p, std::alloc::Layout::from_size_align(self.n, 4096).unwrap()); }
        self.n = 0;
    }
}
impl Drop for Aligned { fn drop(&mut self) { unsafe { self.release() } } }
