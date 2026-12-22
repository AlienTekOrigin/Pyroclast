// GGUF v3 reader: metadata, the tensor directory across shards, and unbuffered reads (the model is bigger than the page
// cache can usefully hold next to the page-locked experts).
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{BufReader, Read, Seek};
#[cfg(windows)]
use std::os::windows::fs::{FileExt, OpenOptionsExt};
#[cfg(not(windows))]
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

/// Positioned read: Windows' `seek_read`, Linux's `read_at`.
#[cfg(windows)]
fn pread(f: &File, buf: &mut [u8], off: u64) -> std::io::Result<usize> { f.seek_read(buf, off) }
#[cfg(not(windows))]
fn pread(f: &File, buf: &mut [u8], off: u64) -> std::io::Result<usize> { f.read_at(buf, off) }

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
    pub fn try_bytes_of(&self, n: usize) -> Option<usize> {
        Some(match self.ty { F32 => n * 4, F16 | BF16 => n * 2, Q8_0 => n / 32 * 34, MXFP4 => n / 32 * 17, NVFP4 => n / 64 * 36, F8 => n, Q4_K => n / 256 * 144, Q5_K => n / 256 * 176, Q6_K => n / 256 * 210, Q4_0 | IQ4_NL => n / 32 * 18, _ => return None })
    }
    pub fn bytes_of(&self, n: usize) -> usize {
        self.try_bytes_of(n).unwrap_or_else(|| panic!("{}: tensor type {} is not supported", self.name, self.ty))
    }
}

pub struct Gguf { pub meta: HashMap<String, Value>, pub tensors: HashMap<String, Tensor>, files: Vec<File>, pub dir: PathBuf }

struct Rd(BufReader<File>);
impl Rd {
    fn bytes(&mut self, n: usize) -> Result<Vec<u8>, String> {
        let mut b = vec![0u8; n];
        self.0.read_exact(&mut b).map_err(|e| format!("GGUF header: {e}"))?;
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

/// Reads one GGUF v3 file's metadata and tensor directory; `path` must be a file.
fn parse_gguf(path: &Path) -> Result<(HashMap<String, Value>, Vec<Tensor>), String> {
    if !path.is_file() { return Err(format!("{}: not a file", path.display())); }
    let f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let size = f.metadata().map_err(|e| e.to_string())?.len();
    let mut r = Rd(BufReader::with_capacity(1 << 20, f));
    if r.bytes(4)? != b"GGUF" || r.u32()? != 3 { return Err(format!("{}: not a GGUF v3 file", path.display())); }
    let (nt, nk) = (r.u64()?, r.u64()?);
    let mut meta = HashMap::new();
    for _ in 0..nk {
        let k = String::from_utf8_lossy(&r.str()?).into_owned();
        let t = r.u32()?;
        let v = r.value(t)?;
        meta.entry(k).or_insert(v);
    }
    let mut tensors = vec![];
    for _ in 0..nt {
        let name = String::from_utf8_lossy(&r.str()?).into_owned();
        let nd = r.u32()?;
        let dims = (0..nd).map(|_| r.u64().map(|x| x as usize)).collect::<Result<Vec<_>, _>>()?;
        let (ty, off) = (r.u32()?, r.u64()?);
        tensors.push(Tensor { name, ty, dims, file: 0, off });
    }
    let base = r.0.stream_position().map_err(|e| e.to_string())?.next_multiple_of(32);
    for t in &mut tensors {
        t.off += base;
        if let Some(bytes) = t.try_bytes_of(t.count()) {
            if t.off + bytes as u64 > size { return Err(format!("{}: {} is cut off (incomplete download?)", path.display(), t.name)); }
        }
    }
    Ok((meta, tensors))
}

/// Opens one file with buffering off (`FILE_FLAG_NO_BUFFERING`, or Linux O_DIRECT when the filesystem takes it).
fn open_unbuffered(path: &Path) -> Result<File, String> {
    #[cfg(windows)]
    let f = OpenOptions::new().read(true).custom_flags(0x2000_0000).open(path); // FILE_FLAG_NO_BUFFERING
    // 0x4000 = O_DIRECT (Linux's unbuffered flag): needs the aligned buffer and offsets below; the page cache
    // takes over on filesystems that refuse it.
    #[cfg(not(windows))]
    let f = OpenOptions::new().read(true).custom_flags(0x4000).open(path).or_else(|_| File::open(path));
    f.map_err(|e| format!("{}: {e}", path.display()))
}

/// One GGUF v3 file only: a path that is a file, without another shard beside it or `-of-` expansion.
fn open_one(path: &Path) -> Result<(File, HashMap<String, Value>, Vec<Tensor>), String> {
    let (meta, tensors) = parse_gguf(path)?;
    let file = open_unbuffered(path)?;
    Ok((file, meta, tensors))
}

/// Whether a file holds only the n-gram table, as a separate PLE file does.
fn ple_only(path: &Path) -> bool {
    parse_gguf(path).is_ok_and(|(_, tensors)| tensors.len() == 1 && tensors[0].name == "per_layer_token_embd.weight")
}

/// The first shard of a model given a .gguf file or a folder.
fn shards(path: &Path) -> Result<Vec<PathBuf>, String> {
    let dir = if path.is_dir() { path } else { path.parent().unwrap_or(Path::new(".")) };
    if path.is_file() && !path.to_string_lossy().contains("-of-") { return Ok(vec![path.into()]); }
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?
        .filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "gguf")).filter(|p| !ple_only(p)).collect();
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
        let mut g = Gguf { meta: HashMap::new(), tensors: HashMap::new(), files: vec![], dir: list[0].parent().unwrap().into() };
        for p in &list {
            let (f, meta, tensors) = open_one(p)?;
            for (k, v) in meta { g.meta.entry(k).or_insert(v); }
            let fi = g.files.len();
            for mut t in tensors {
                t.file = fi;
                g.tensors.insert(t.name.clone(), t);
            }
            g.files.push(f);
        }
        Ok(g)
    }

    /// Appends one file and takes the named tensors from it; model metadata and other tensors win.
    pub fn adopt(&mut self, path: &Path, names: &[&str]) -> Result<(), String> {
        let (f, meta, tensors) = open_one(path)?;
        for name in names {
            if !tensors.iter().any(|t| t.name == *name) { return Err(format!("{}: no tensor {name}", path.display())); }
        }
        let fi = self.files.len();
        for (k, v) in meta { self.meta.entry(k).or_insert(v); }
        for mut t in tensors {
            if names.contains(&t.name.as_str()) {
                t.file = fi;
                self.tensors.insert(t.name.clone(), t);
            }
        }
        self.files.push(f);
        Ok(())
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
    fn reserve(&mut self, n: usize) {
        if n <= self.n { return; }
        unsafe {
            self.release();
            let l = std::alloc::Layout::from_size_align(n, 4096).unwrap();
            self.p = std::alloc::alloc_zeroed(l);
            if self.p.is_null() { std::alloc::handle_alloc_error(l); }
        }
        self.n = n;
    }
    fn slice(&mut self) -> &mut [u8] { unsafe { std::slice::from_raw_parts_mut(self.p, self.n) } }
    unsafe fn release(&mut self) {
        if self.n > 0 { std::alloc::dealloc(self.p, std::alloc::Layout::from_size_align(self.n, 4096).unwrap()); }
        self.n = 0;
    }
}
impl Drop for Aligned { fn drop(&mut self) { unsafe { self.release() } } }

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Clone, Copy)]
    enum M<'a> { Int(i32), Str(&'a str) }
    struct T<'a> { name: &'a str, ty: u32, dims: &'a [usize], data: &'a [u8] }

    fn temp_dir(tag: &str) -> PathBuf {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let d = std::env::temp_dir().join(format!("pyroclast-gguf-{}-{}-{}", std::process::id(), tag, NEXT.fetch_add(1, Ordering::Relaxed)));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn write_gguf(path: &Path, meta: &[(&str, M)], tensors: &[T]) {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        b.extend_from_slice(&(meta.len() as u64).to_le_bytes());
        for &(k, v) in meta {
            b.extend_from_slice(&(k.len() as u64).to_le_bytes());
            b.extend_from_slice(k.as_bytes());
            match v {
                M::Int(x) => { b.extend_from_slice(&4u32.to_le_bytes()); b.extend_from_slice(&(x as u32).to_le_bytes()); }
                M::Str(s) => { b.extend_from_slice(&8u32.to_le_bytes()); b.extend_from_slice(&(s.len() as u64).to_le_bytes()); b.extend_from_slice(s.as_bytes()); }
            }
        }
        let mut data = Vec::new();
        for t in tensors {
            let off = data.len() as u64;
            b.extend_from_slice(&(t.name.len() as u64).to_le_bytes());
            b.extend_from_slice(t.name.as_bytes());
            b.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for &d in t.dims { b.extend_from_slice(&(d as u64).to_le_bytes()); }
            b.extend_from_slice(&t.ty.to_le_bytes());
            b.extend_from_slice(&off.to_le_bytes());
            data.extend_from_slice(t.data);
        }
        let base = b.len().next_multiple_of(32);
        b.resize(base, 0);
        b.extend_from_slice(&data);
        std::fs::write(path, b).unwrap();
    }

    #[test]
    fn single_file_open_and_adopt() {
        let d = temp_dir("adopt");
        let model = d.join("model.gguf");
        write_gguf(&model, &[("keep", M::Int(1)), ("only", M::Int(2))], &[T { name: "per_layer_token_embd.weight", ty: F8, dims: &[4], data: &[1, 2, 3, 4] }]);
        let mut g = Gguf::open(&model).unwrap();
        assert!(g.adopt(&d.join("missing.gguf"), &["per_layer_token_embd.weight"]).is_err());
        assert!(g.adopt(&d, &["per_layer_token_embd.weight"]).is_err());
        let no = d.join("no.gguf");
        write_gguf(&no, &[], &[T { name: "other.weight", ty: F8, dims: &[4], data: &[0, 0, 0, 0] }]);
        assert!(g.adopt(&no, &["per_layer_token_embd.weight"]).is_err());

        let data = [9u8, 8, 7, 6, 5, 4, 3, 2];
        let extra = d.join("table.bin");
        write_gguf(&extra, &[("keep", M::Int(9)), ("extra", M::Int(3))], &[T { name: "per_layer_token_embd.weight", ty: F8, dims: &[8], data: &data }]);
        g.adopt(&extra, &["per_layer_token_embd.weight"]).unwrap();
        let t = g.tensor("per_layer_token_embd.weight").unwrap();
        assert_eq!((t.ty, t.dims.as_slice(), t.file), (F8, &[8][..], 1));
        assert_eq!(g.int("keep"), Some(1));
        assert_eq!(g.int("only"), Some(2));
        assert_eq!(g.int("extra"), Some(3));
        let mut buf = Aligned::new();
        assert_eq!(g.read(t, 0, 8, &mut buf).unwrap(), &data[..]);

        let direct = d.join("direct.gguf_file");
        write_gguf(&direct, &[("arch", M::Str("qwen4exp"))], &[T { name: "x", ty: F8, dims: &[4], data: &[1, 2, 3, 4] }]);
        assert!(Gguf::open(&direct).is_ok());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn shards_skip_ple_only_files() {
        let d = temp_dir("shards");
        let model = d.join("model.gguf");
        write_gguf(&model, &[], &[T { name: "blk.0.weight", ty: F8, dims: &[4], data: &[1, 2, 3, 4] }]);
        let ple = d.join("Qwen4-35B-A3B-PLE-BF16.gguf");
        write_gguf(&ple, &[], &[T { name: "per_layer_token_embd.weight", ty: F8, dims: &[4], data: &[5, 6, 7, 8] }]);
        let g = Gguf::open(&d).unwrap();
        assert!(g.tensor("blk.0.weight").is_ok());
        assert!(g.tensor("per_layer_token_embd.weight").is_err());
        assert_eq!(Gguf::open(&ple).unwrap().tensor("per_layer_token_embd.weight").unwrap().ty, F8);
        assert_eq!(shards(&ple).unwrap(), vec![ple.clone()]);

        let arb = d.join("table.gguf_file");
        write_gguf(&arb, &[], &[T { name: "per_layer_token_embd.weight", ty: F8, dims: &[4], data: &[1, 2, 3, 4] }]);
        assert_eq!(shards(&arb).unwrap(), vec![arb.clone()]);
        assert!(Gguf::open(&arb).is_ok());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn numbered_shards_unchanged() {
        let d = temp_dir("numbered");
        let a = d.join("qwen-00001-of-00002.gguf");
        let b = d.join("qwen-00002-of-00002.gguf");
        write_gguf(&a, &[], &[T { name: "a.weight", ty: F8, dims: &[4], data: &[1, 2, 3, 4] }]);
        write_gguf(&b, &[], &[T { name: "b.weight", ty: F8, dims: &[4], data: &[5, 6, 7, 8] }]);
        let ple = d.join("qwen-PLE.gguf");
        write_gguf(&ple, &[], &[T { name: "per_layer_token_embd.weight", ty: F8, dims: &[4], data: &[9, 10, 11, 12] }]);
        assert_eq!(shards(&a).unwrap(), vec![a.clone(), b.clone()]);
        let g = Gguf::open(&a).unwrap();
        assert!(g.tensor("a.weight").is_ok() && g.tensor("b.weight").is_ok());
        assert!(g.tensor("per_layer_token_embd.weight").is_err());
        let _ = std::fs::remove_dir_all(&d);
    }
}
