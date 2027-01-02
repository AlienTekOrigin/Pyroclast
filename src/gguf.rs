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
pub const Q4_1: u32 = 3;
pub const Q5_0: u32 = 6; // 32 weights: an f16 scale, the fifth bits, then 4 bits each
pub const Q5_1: u32 = 7; // 32 weights: an f16 scale, an f16 to add, the fifth bits, then 4 bits each
pub const Q8_0: u32 = 8;
pub const Q2_K: u32 = 10;
pub const Q3_K: u32 = 11;
pub const Q4_K: u32 = 12;
pub const Q5_K: u32 = 13;
pub const Q6_K: u32 = 14;
pub const IQ2_XXS: u32 = 16; // the "i-quants": weights in groups of 4 or 8, each group one entry of a codebook, see qwen4/iq.rs
pub const IQ2_XS: u32 = 17;
pub const IQ3_XXS: u32 = 18;
pub const IQ1_S: u32 = 19;
pub const IQ4_NL: u32 = 20;
pub const IQ3_S: u32 = 21;
pub const IQ2_S: u32 = 22;
pub const IQ4_XS: u32 = 23;
pub const IQ1_M: u32 = 29;
pub const BF16: u32 = 30;
pub const MXFP4: u32 = 39;
pub const NVFP4: u32 = 40; // 64 weights: four scales, then 4 bits each
pub const Q1_0: u32 = 41; // 128 weights: an f16 scale, then one sign bit each
pub const Q2_0: u32 = 42; // 64 weights: an f16 scale, then 2 bits each
pub const F8: u32 = 43; // FP8 (E4M3), a byte per number

impl Tensor {
    pub fn count(&self) -> usize { self.dims.iter().product() }
    /// Bytes of `n` consecutive elements (a multiple of the block size).
    pub fn try_bytes_of(&self, n: usize) -> Option<usize> {
        Some(match self.ty { F32 => n * 4, F16 | BF16 => n * 2, Q8_0 => n / 32 * 34, Q4_1 => n / 32 * 20, Q5_0 => n / 32 * 22, Q5_1 => n / 32 * 24, MXFP4 => n / 32 * 17, NVFP4 => n / 64 * 36, F8 => n, Q4_K => n / 256 * 144, Q5_K => n / 256 * 176, Q6_K => n / 256 * 210, Q4_0 | IQ4_NL => n / 32 * 18,
            Q2_K => n / 256 * 84, Q3_K => n / 256 * 110, Q1_0 if n % 128 == 0 => n / 128 * 18, Q2_0 => n / 64 * 18, IQ1_S => n / 256 * 50,
            IQ1_M => n / 256 * 56, IQ2_XXS => n / 256 * 66, IQ2_XS => n / 256 * 74, IQ2_S => n / 256 * 82, IQ3_XXS => n / 256 * 98, IQ3_S => n / 256 * 110, IQ4_XS => n / 256 * 136, _ => return None })
    }
    pub fn bytes_of(&self, n: usize) -> usize {
        self.try_bytes_of(n).unwrap_or_else(|| panic!("{}: tensor type {} is not supported", self.name, self.ty))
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

/// One GGUF v3 file only, without the other parts of a split model: the file, its metadata, its tensors.
fn open_one(path: &Path) -> Result<(File, HashMap<String, Value>, Vec<Tensor>), String> { open_part_with(path, None, false) }
/// The same, optionally through the page cache (for picture readers, which stream their layers from the file).
fn open_part_with(path: &Path, whole: Option<u64>, cached: bool) -> Result<(File, HashMap<String, Value>, Vec<Tensor>), String> {
    let f = if cached { File::open(path) } else { open_raw(path) }.map_err(|e| format!("{}: {e}", path.display()))?;
    let size = match whole { Some(n) => n, None => f.metadata().map_err(|e| e.to_string())?.len() };
    let mut r = Rd::new(&f);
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
        let mut dims = (0..nd).map(|_| r.u64().map(|x| x as usize)).collect::<Result<Vec<_>, _>>()?;
        // Some programs always write four sizes: [128, 160003584, 1, 1], [4, 1, 1, 1]. Keep a genuine 2D [4, 1] as it is.
        if dims.len() > 2 { while dims.len() > 1 && dims.last() == Some(&1) { dims.pop(); } }
        let (ty, off) = (r.u32()?, r.u64()?);
        tensors.push(Tensor { name, ty, dims, file: 0, off });
    }
    // GGUF writers may align the tensor data to 4096 bytes; 32 is only the default.
    // The spec requires a positive multiple of 8; anything else is a writer error, not a reader's to guess.
    let alignment = match meta.get("general.alignment") {
        Some(Value::Int(n)) if *n > 0 && *n % 8 == 0 => *n as usize,
        Some(_) => return Err(format!("{}: invalid general.alignment (must be a positive multiple of 8)", path.display())),
        None => 32,
    };
    let base = r.position().next_multiple_of(alignment as u64);
    for t in &mut tensors {
        if t.ty == Q1_0 && !t.dims.first().is_some_and(|&n| n > 0 && n % 128 == 0) {
            return Err(format!("{}: Q1_0 needs whole blocks of 128 weights per row", t.name));
        }
        t.off = t.off.checked_add(base).ok_or_else(|| format!("{}: invalid tensor offset", t.name))?;
        let count = t.dims.iter().try_fold(1usize, |n, &d| n.checked_mul(d)).ok_or_else(|| format!("{}: invalid tensor size", t.name))?;
        // a type that is not supported gets its message from whoever needs the tensor
        if t.try_bytes_of(count).is_some_and(|n| t.off > size || n as u64 > size - t.off) { return Err(format!("{}: {} is cut off (incomplete download?)", path.display(), t.name)); }
    }
    Ok((f, meta, tensors))
}

/// A numbered GGUF stem, as in "Name-00002-of-00003". The name itself may contain "-of-".
pub fn split_part(stem: &str) -> Option<(&str, usize, usize)> {
    let (rest, of) = stem.rsplit_once("-of-")?;
    let (name, n) = rest.rsplit_once('-')?;
    let number = |s: &str| s.len() == 5 && s.bytes().all(|c| c.is_ascii_digit());
    if !number(n) || !number(of) { return None; }
    Some((name, n.parse().ok()?, of.parse().ok()?))
}

fn shard_key(path: &Path) -> Option<(&str, usize)> {
    let (name, _, of) = split_part(path.file_stem()?.to_str()?)?;
    Some((name, of))
}

/// Whether this is a separate n-gram table (--ple) and not a part of the model. The second half of a split model may hold just the
/// table as well (Unsloth's Qwen4 files do): numbered parts always belong to the model.
fn ple_only(path: &Path) -> bool {
    if shard_key(path).is_some() { return false; }
    // how many tensors there are is at the very beginning; only a file with one is worth reading
    let one = |f: File| { let mut r = Rd::new(&f); Ok::<bool, String>(r.bytes(4)? == b"GGUF" && r.u32()? == 3 && r.u64()? == 1) };
    open_raw(path).is_ok_and(|f| one(f).unwrap_or(false)) && open_one(path).is_ok_and(|(_, _, t)| t[0].name == "per_layer_token_embd.weight")
}

/// What a format of numbers is called.
pub fn format_name(ty: u32) -> String {
    const NAMES: [(u32, &str); 26] = [(F32, "F32"), (F16, "F16"), (Q4_0, "Q4_0"), (Q4_1, "Q4_1"), (6, "Q5_0"), (Q5_1, "Q5_1"), (Q8_0, "Q8_0"), (Q2_K, "Q2_K"), (Q3_K, "Q3_K"), (Q4_K, "Q4_K"), (Q5_K, "Q5_K"), (Q6_K, "Q6_K"),
        (IQ2_XXS, "IQ2_XXS"), (IQ2_XS, "IQ2_XS"), (IQ3_XXS, "IQ3_XXS"), (IQ1_S, "IQ1_S"), (IQ4_NL, "IQ4_NL"), (IQ3_S, "IQ3_S"), (IQ2_S, "IQ2_S"), (IQ4_XS, "IQ4_XS"), (IQ1_M, "IQ1_M"), (BF16, "BF16"), (MXFP4, "MXFP4"), (NVFP4, "NVFP4"), (Q1_0, "Q1_0"), (F8, "FP8")];
    NAMES.iter().find(|n| n.0 == ty).map_or(format!("type {ty}"), |n| n.1.into())
}

/// The formats of n-gram tables that some kind of model can use.
pub fn is_table(ty: u32) -> bool { matches!(ty, IQ4_NL | Q8_0 | BF16 | F8) }
/// Those that Qwen4 35B-A3B and Qwen3.8-Flash-Next can use besides, see qwen4/any.rs.
pub fn is_more_table(ty: u32) -> bool { matches!(ty, Q4_0 | Q4_1 | Q5_0 | Q5_1 | F16) }
/// What Hy4.1 Flash's can be in besides.
pub fn is_hy4_table(ty: u32) -> bool { ty == MXFP4 || is_more_table(ty) }
/// Those that only DeepSeek's can have: its rows are read one by one and have 256 numbers.
pub fn is_k_table(ty: u32) -> bool { matches!(ty, Q2_K | Q3_K | Q4_K | Q5_K | Q6_K) }
/// Whether a file is called an n-gram table: some makers write engram, others ngram, which is in both.
pub fn is_table_name(name: &str) -> bool { name.to_lowercase().contains("ngram") }
/// A separate n-gram table for a model that has none, or one in a format that cannot be used: a file with such a name (*.gguf or
/// *.gguf_file) in the model's folder, in a folder engram or ngram there, or the same one folder up.
/// `fits`: whether the model can use a format.
pub fn table_near(dir: &Path, fits: impl Fn(u32) -> bool) -> Option<PathBuf> {
    let up = dir.parent().unwrap_or(dir);
    for d in [dir.to_path_buf(), dir.join("engram"), dir.join("ngram"), up.to_path_buf(), up.join("engram"), up.join("ngram")] {
        let Ok(list) = std::fs::read_dir(d) else { continue };
        let mut all: Vec<PathBuf> = list.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| { let n = name_of(p).to_lowercase(); n.ends_with(".gguf") || n.ends_with(".gguf_file") }).collect();
        all.sort();
        let mut v: Vec<PathBuf> = all.iter().filter(|p| is_table_name(&name_of(p).to_lowercase())).cloned().collect();
        if let Some(p) = v.drain(..).find(|p| open_one(p).is_ok_and(|(_, _, t)| t.iter().any(|t| t.name == "per_layer_token_embd.weight" && fits(t.ty)))) { return Some(p); }
        // Some split releases keep the Engram table alone in a -00002-of-0000N shard with no "engram" in its name.
        if let Some(p) = all.into_iter().find(|p| open_one(p).is_ok_and(|(_, _, t)| t.len() == 1 && t[0].name == "per_layer_token_embd.weight" && fits(t[0].ty))) { return Some(p); }
    }
    None
}

/// Files that lie beside a model without being part of it: draft models and picture readers.
pub fn is_draft(name: &str) -> bool { let n = name.to_lowercase(); n.starts_with("mtp") || n.starts_with("dspark") || n.starts_with("dflash") || n.starts_with("dfly") || n.ends_with("-dflash.gguf") || n.ends_with("-dfly.gguf") || n.split_once("-dfly").is_some_and(|x| x.1.starts_with(|c: char| c.is_ascii_digit())) }
pub fn is_companion(name: &str) -> bool { is_draft(name) || name.to_lowercase().contains("mmproj") }
/// A LoRA or other adapter file, not a model or a model shard.
pub fn is_adapter(path: &Path) -> bool {
    open_one(path).is_ok_and(|(_, meta, _)| matches!(meta.get("general.type"), Some(Value::Str(t)) if t.as_slice() == b"adapter"))
}
/// A draft model (or a picture reader) for the model in `dir`: a file whose name `is` one and that `fits`, in that folder or, if there is none, in the folder of
/// another model that lies in the same `models` folder. `fits` is also told whether the file lies beside the model. Finetunes rarely come with one, and that of the model they were made from still
/// guesses well. What it guesses is checked, so it changes how fast the text comes and not the text.
pub fn draft_near(dir: &Path, is: impl Fn(&str) -> bool, fits: impl Fn(&Gguf, bool) -> bool) -> Option<PathBuf> {
    let list = |d: &Path| -> Vec<PathBuf> { let mut v: Vec<PathBuf> = std::fs::read_dir(d).into_iter().flatten().filter_map(|e| e.ok()).map(|e| e.path()).collect(); v.sort(); v };
    let drafts = |d: &Path| -> Vec<PathBuf> { list(d).into_iter().filter(|p| { let n = name_of(p); n.ends_with(".gguf") && is(&n) }).collect() };
    // one that cannot be opened is taken: loading it then says what is wrong with it
    if let Some(p) = drafts(dir).into_iter().find(|p| Gguf::open(p).map_or(true, |g| fits(&g, true))) { return Some(p); }
    let models = dir.ancestors().skip(1).take(3).find(|d| name_of(d).eq_ignore_ascii_case("models")).or(dir.parent())?;
    let folders: Vec<PathBuf> = list(models).into_iter().filter(|p| p.is_dir()).flat_map(|d| { let inner: Vec<PathBuf> = list(&d).into_iter().filter(|p| p.is_dir()).collect(); std::iter::once(d).chain(inner) }).filter(|d| d != dir).collect();
    // the folder whose name begins most like this one's comes first
    let mine = dir.strip_prefix(models).map_or(String::new(), |p| p.to_string_lossy().to_lowercase());
    let alike = |d: &Path| d.strip_prefix(models).map_or(0, |p| p.to_string_lossy().to_lowercase().chars().zip(mine.chars()).take_while(|(a, b)| a == b).count());
    let mut found: Vec<(usize, PathBuf)> = folders.iter().flat_map(|d| { let n = alike(d); drafts(d).into_iter().map(move |p| (n, p)) }).collect();
    found.sort_by_key(|f| std::cmp::Reverse(f.0));
    found.into_iter().map(|f| f.1).find(|p| Gguf::open(p).is_ok_and(|g| fits(&g, false)))
}
/// The adapter with this file name: beside the model in `dir`, in the folder of another model, or in the folders of `look_also`.
pub fn adapter_near(dir: &Path, name: &str) -> Option<PathBuf> {
    draft_near(dir, |n| n == name, |_, _| true).or_else(|| {
        let mut found = None;
        for d in PLACES.lock().unwrap().iter() { walk(d, 4, &mut |p| if found.is_none() && name_of(&p) == name { found = Some(p); }); }
        found
    })
}
fn name_of(p: &Path) -> String { p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default() }

/// Where parts of a split model may lie if they are not beside the others: folders with models on other drives, for example.
static PLACES: std::sync::Mutex<Vec<PathBuf>> = std::sync::Mutex::new(vec![]);
pub fn look_also(folders: Vec<PathBuf>) { *PLACES.lock().unwrap() = folders; }
/// The files in a folder and the folders in it, without hidden ones.
fn walk(dir: &Path, deep: usize, take: &mut dyn FnMut(PathBuf)) {
    let mut list: Vec<PathBuf> = std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| !name_of(p).starts_with('.')).collect();
    list.sort();
    for p in list { if p.is_dir() { if deep > 0 { walk(&p, deep - 1, take); } } else { take(p); } }
}
/// The parts that are missing among `own`, from the folders of `look_also` and those in them: files with the same name but for the number.
pub fn elsewhere(own: &[PathBuf]) -> Vec<PathBuf> {
    let part = |p: &Path| { let n = name_of(p); let stem = n.get(..n.len().saturating_sub(5)).filter(|_| n.to_lowercase().ends_with(".gguf"))?; split_part(stem).map(|(a, i, of)| (a.to_string(), i, of)) };
    let Some((name, _, of)) = own.first().and_then(|p| part(p)) else { return vec![] };
    let mut there: Vec<usize> = own.iter().filter_map(|p| part(p)).map(|p| p.1).collect();
    let mut found = vec![];
    if there.len() < of { for d in PLACES.lock().unwrap().clone() { walk(&d, 4, &mut |p| if let Some((n, i, o)) = part(&p) { if n == name && o == of && !there.contains(&i) { there.push(i); found.push(p); } }); } }
    found
}
/// The folder with the model, given one that itself holds only what belongs to a model, such as its picture reader: the one folder in it that has a model.
pub fn folder_of_model(path: PathBuf) -> Result<PathBuf, String> {
    let has = |d: &Path| std::fs::read_dir(d).into_iter().flatten().flatten().any(|e| { let n = e.file_name().to_string_lossy().to_lowercase(); n.ends_with(".gguf") && !is_companion(&n) && !is_table_name(&n) });
    if !path.is_dir() || has(&path) { return Ok(path); }
    let mut inner: Vec<PathBuf> = std::fs::read_dir(&path).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.is_dir() && has(p)).collect();
    inner.sort();
    match inner.len() { 0 => Ok(path), 1 => Ok(inner.remove(0)), _ => Err(format!("{} has several models in it. Please name one of its folders: {}", path.display(), inner.iter().map(|p| name_of(p)).collect::<Vec<_>>().join(", "))) }
}

/// The parts of a model given a .gguf file or a folder.
fn shards(path: &Path) -> Result<Vec<PathBuf>, String> {
    // Only an existing numbered file selects siblings. A missing path must not open another model.
    let meta = path.metadata().map_err(|e| format!("{}: {e}", path.display()))?;
    let gguf = |p: &Path| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("gguf"));
    let (dir, key) = if meta.is_file() {
        let Some(k) = shard_key(path).filter(|_| gguf(path)) else { return Ok(vec![path.into()]); };
        (path.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new(".")), Some(k))
    } else { (path, None) };
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?
        .filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| gguf(p) && p.is_file())
        .filter(|p| match key { Some(k) => shard_key(p) == Some(k), None => !ple_only(p) }).collect();
    if key.is_none() && v.iter().any(|p| !is_companion(&name_of(p))) {
        v.retain(|p| !is_companion(&name_of(p)));
        v.retain(|p| !is_adapter(p));
    }
    v.sort();
    if v.is_empty() { return Err(format!("no .gguf file in {}", dir.display())); }
    v.extend(elsewhere(&v));
    Ok(v)
}

impl Gguf {
    pub fn open(path: &Path) -> Result<Gguf, String> { Self::open_with(path, false) }
    /// Opens through the page cache. Used for picture readers, which stream their layers from the file instead of staying in RAM.
    pub fn open_cached(path: &Path) -> Result<Gguf, String> { Self::open_with(path, true) }
    fn open_with(path: &Path, cached: bool) -> Result<Gguf, String> {
        let list = shards(path)?;
        Gguf::of_with(list.into_iter().map(|p| (p, None)).collect(), cached)
    }
    /// A model of which only the beginnings of its files are here, each with the size of the whole file: enough to say whether it can run,
    /// not to load it.
    pub fn beginnings(list: Vec<(PathBuf, u64)>) -> Result<Gguf, String> { Gguf::of(list.into_iter().map(|(p, n)| (p, Some(n))).collect()) }
    fn of(list: Vec<(PathBuf, Option<u64>)>) -> Result<Gguf, String> { Gguf::of_with(list, false) }
    fn of_with(list: Vec<(PathBuf, Option<u64>)>, cached: bool) -> Result<Gguf, String> {
        let first = list.first().ok_or("no file")?;
        let mut g = Gguf { meta: HashMap::new(), tensors: HashMap::new(), files: vec![], paths: list.iter().map(|p| p.0.clone()).collect(), dir: first.0.parent().unwrap().into() };
        for (fi, (p, whole)) in list.iter().enumerate() {
            let (f, meta, tensors) = open_part_with(p, *whole, cached)?;
            for (k, v) in meta { g.meta.entry(k).or_insert(v); }
            for mut t in tensors {
                t.file = fi;
                g.tensors.insert(t.name.clone(), t);
            }
            g.files.push(f);
        }
        Ok(g)
    }

    /// A draft model given a file or a folder, which may be the folder of the model itself.
    pub fn open_draft(path: &Path) -> Result<Gguf, String> {
        let mut v: Vec<PathBuf> = if path.is_dir() { std::fs::read_dir(path).map_err(|e| format!("{}: {e}", path.display()))?.filter_map(|e| e.ok()).map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "gguf") && is_draft(&name_of(p))).collect() } else { vec![] };
        v.sort();
        Gguf::open(v.first().map_or(path, |p| p))
    }

    /// Takes the tensor `name` from another file, and `also` if it is there; everything else stays that of the model.
    pub fn adopt(&mut self, path: &Path, name: &str, also: &str) -> Result<(), String> {
        let (f, _, tensors) = open_one(path)?;
        if !tensors.iter().any(|t| t.name == name) { return Err(format!("{}: no tensor {name}", path.display())); }
        for mut t in tensors {
            if t.name == name || t.name == also { t.file = self.files.len(); self.tensors.insert(t.name.clone(), t); }
        }
        self.files.push(f);
        self.paths.push(path.into());
        Ok(())
    }
    /// A file of which only the list of tensors is known, for tests.
    #[cfg(test)]
    pub fn listed(list: Vec<Tensor>) -> Gguf { Gguf { meta: HashMap::new(), tensors: list.into_iter().map(|t| (t.name.clone(), t)).collect(), files: vec![], paths: vec![], dir: PathBuf::new() } }
    pub fn int(&self, k: &str) -> Option<i64> { match self.meta.get(k) { Some(Value::Int(i)) => Some(*i), _ => None } }
    pub fn tensor(&self, name: &str) -> Result<&Tensor, String> { self.tensors.get(name).ok_or_else(|| format!("the model has no tensor {name}")) }

    /// The same files opened once more, for a thread of its own: Windows does the reads through one open file one after another.
    pub fn twin(&self) -> Result<Gguf, String> {
        let files = self.paths.iter().map(|p| open_raw(p).map_err(|e| format!("{}: {e}", p.display()))).collect::<Result<Vec<_>, _>>()?;
        Ok(Gguf { meta: HashMap::new(), tensors: self.tensors.clone(), files, paths: self.paths.clone(), dir: self.dir.clone() })
    }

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
    /// The numbers of a small tensor that the file holds as F32, F16 or BF16.
    pub fn floats(&self, name: &str) -> Result<Vec<f32>, String> {
        let t = self.tensor(name)?;
        let mut b = Aligned::new();
        let d = self.read(t, 0, t.count(), &mut b)?;
        Ok(match t.ty {
            F32 => d.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            F16 => d.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes(c.try_into().unwrap()))).collect(),
            BF16 => d.chunks_exact(2).map(|x| bf16_to_f32(u16::from_le_bytes([x[0], x[1]]))).collect(),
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
/// BF16 is F32 without the lower 16 bits.
pub fn bf16_to_f32(h: u16) -> f32 { f32::from_bits(u32::from(h) << 16) }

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
        let alignment = meta.iter().find_map(|(k, v)| {
            if *k == "general.alignment" {
                if let M::Int(n) = v { Some(*n as usize) } else { None }
            } else { None }
        }).unwrap_or(32);
        let base = b.len().next_multiple_of(alignment);
        b.resize(base, 0);
        b.extend_from_slice(&data);
        std::fs::write(path, b).unwrap();
    }

    #[test] fn parts_and_models_in_other_folders() {
        let d = std::env::temp_dir().join(format!("pyroclast-parts-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let put = |p: &str| { let p = d.join(p); std::fs::create_dir_all(p.parent().unwrap()).unwrap(); std::fs::write(&p, b"x").unwrap(); p };
        let one = put("sata/M-Q4_K-00001-of-00003.gguf");
        let (two, _, _) = (put("nvme/deep/M-Q4_K-00002-of-00003.gguf"), put("nvme/N-Q4_K-00003-of-00003.gguf"), put("nvme/M-Q4_K-00003-of-00004.gguf"));
        assert!(elsewhere(&[one.clone()]).is_empty()); // nowhere to look
        look_also(vec![d.join("nvme"), d.join("sata")]);
        assert_eq!(elsewhere(&[one.clone()]), [two.clone()]);
        assert_eq!(shards(&one).unwrap(), [one.clone(), two]);
        assert!(elsewhere(&[put("sata/Whole.gguf")]).is_empty());
        look_also(vec![]);
        // a folder with only the picture reader stands for the one model in it
        put("up/mmproj-BF16.gguf"); put("up/MXFP4/A-00001-of-00002.gguf"); put("up/MTP/mtp-A.gguf");
        assert_eq!(folder_of_model(d.join("up")).unwrap(), d.join("up").join("MXFP4"));
        put("up/Q8_0/A.gguf");
        assert!(folder_of_model(d.join("up")).unwrap_err().ends_with("MXFP4, Q8_0"));
        put("up/B.gguf");
        assert_eq!(folder_of_model(d.join("up")).unwrap(), d.join("up"));
        std::fs::remove_dir_all(&d).unwrap();
    }
    #[test]
    fn q1_rows_have_whole_blocks() {
        let dir = temp_dir("q1");
        let path = dir.join("model.gguf");
        let write = |dims: &[usize], data: &[u8]| write_gguf(&path, &[], &[T { name: "weights", ty: Q1_0, dims, data }]);
        write(&[64, 4], &[0; 36]);
        assert!(Gguf::open(&path).err().unwrap().contains("128 weights"));
        write(&[256, 1], &[0; 35]);
        assert!(Gguf::open(&path).err().unwrap().contains("cut off"));
        write(&[128, 2], &[0; 36]);
        let g = Gguf::open(&path).unwrap();
        let t = g.tensor("weights").unwrap();
        assert_eq!(t.try_bytes_of(127), None);
        assert_eq!(t.bytes_of(128), 18);
        assert_eq!(t.bytes_of(t.count()), 36);
        drop(g);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ones_at_the_end_of_a_size_mean_nothing() {
        let d = temp_dir("ones");
        let p = d.join("model.gguf");
        let t = |name, dims| T { name, ty: F8, dims, data: &[1, 2, 3, 4] };
        write_gguf(&p, &[], &[t("a", &[2, 2, 1, 1]), t("b", &[4, 1, 1, 1]), t("c", &[1, 2, 2, 1]), t("d", &[4, 1]), t("e", &[4]), t("f", &[2, 2])]);
        let g = Gguf::open(&p).unwrap();
        for (name, dims) in [("a", &[2, 2][..]), ("b", &[4]), ("c", &[1, 2, 2]), ("d", &[4, 1]), ("e", &[4]), ("f", &[2, 2])] {
            let t = g.tensor(name).unwrap();
            assert_eq!((t.dims.as_slice(), t.count()), (dims, 4), "{name}");
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn gguf_alignment_is_honoured() {
        let d = temp_dir("alignment");
        let p = d.join("aligned.gguf");
        let data = [1, 2, 3, 4];
        write_gguf(&p, &[("general.alignment", M::Int(4096))], &[T { name: "x", ty: F8, dims: &[4], data: &data }]);
        let g = Gguf::open(&p).unwrap();
        let t = g.tensor("x").unwrap();
        assert_eq!(t.off % 4096, 0);
        let mut buf = Aligned::new();
        assert_eq!(g.read(t, 0, 4, &mut buf).unwrap(), &data[..]);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn gguf_rejects_a_bad_alignment() {
        let d = temp_dir("bad-alignment");
        let mut n = 0;
        for bad in [M::Int(1), M::Int(7), M::Str("4096")] {
            n += 1;
            let p = d.join(format!("bad-{n}.gguf"));
            let data = [1, 2, 3, 4];
            write_gguf(&p, &[("general.alignment", bad)], &[T { name: "x", ty: F8, dims: &[4], data: &data }]);
            let r = Gguf::open(&p);
            assert!(r.is_err(), "alignment case {n} opened without an error");
            if let Err(e) = r { assert!(e.contains("invalid general.alignment"), "{e}"); }
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn single_file_open_and_adopt() {
        let d = temp_dir("adopt");
        let model = d.join("model.gguf");
        write_gguf(&model, &[("keep", M::Int(1)), ("only", M::Int(2))], &[T { name: "per_layer_token_embd.weight", ty: F8, dims: &[4], data: &[1, 2, 3, 4] }]);
        let mut g = Gguf::open(&model).unwrap();
        assert!(g.adopt(&d.join("missing.gguf"), "per_layer_token_embd.weight", "per_layer_token_embd.scale").is_err());
        assert!(g.adopt(&d, "per_layer_token_embd.weight", "per_layer_token_embd.scale").is_err());
        let no = d.join("no.gguf");
        write_gguf(&no, &[], &[T { name: "other.weight", ty: F8, dims: &[4], data: &[0, 0, 0, 0] }]);
        assert!(g.adopt(&no, "per_layer_token_embd.weight", "per_layer_token_embd.scale").is_err());

        let data = [9u8, 8, 7, 6, 5, 4, 3, 2];
        let extra = d.join("table.bin");
        write_gguf(&extra, &[("keep", M::Int(9)), ("extra", M::Int(3))], &[T { name: "per_layer_token_embd.weight", ty: F8, dims: &[8], data: &data }]);
        g.adopt(&extra, "per_layer_token_embd.weight", "per_layer_token_embd.scale").unwrap();
        let t = g.tensor("per_layer_token_embd.weight").unwrap();
        assert_eq!((t.ty, t.dims.as_slice(), t.file), (F8, &[8][..], 1));
        assert_eq!(g.int("keep"), Some(1));
        assert_eq!(g.int("only"), Some(2));
        assert_eq!(g.int("extra"), None);
        assert_eq!(g.paths, [model.clone(), extra.clone()]);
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
    fn folder_without_companions() {
        let d = temp_dir("companions");
        let one = |name: &str, tensor: &str| { let p = d.join(name); write_gguf(&p, &[], &[T { name: tensor, ty: F8, dims: &[4], data: &[1, 2, 3, 4] }]); p };
        // a folder with nothing but a draft model or a picture reader still opens
        let draft = one("dflash-Muse-Q4_0.gguf", "draft.weight");
        assert_eq!(shards(&d).unwrap(), vec![draft.clone()]);
        one("mmproj-Muse-BF16.gguf", "eyes.weight");
        one("Qwen4-mmproj-F16.gguf", "eyes.weight");
        let model = one("Muse-Q4_K_M.gguf", "blk.0.weight");
        assert_eq!(shards(&d).unwrap(), vec![model]);
        assert!(Gguf::open(&d).unwrap().tensor("draft.weight").is_err());
        // as a draft, the same folder means the draft model
        assert_eq!(Gguf::open_draft(&d).unwrap().paths, vec![draft.clone()]);
        assert_eq!(Gguf::open_draft(&draft).unwrap().paths, vec![draft]);
        // a model in parts beside its draft head
        let e = temp_dir("companions-parts");
        let part = |name: &str| { let p = e.join(name); write_gguf(&p, &[], &[T { name, ty: F8, dims: &[4], data: &[1, 2, 3, 4] }]); p };
        let (a, b) = (part("qwen-00001-of-00002.gguf"), part("qwen-00002-of-00002.gguf"));
        part("mtp-qwen.gguf");
        assert_eq!(shards(&e).unwrap(), vec![a, b]);
        for x in [d, e] { let _ = std::fs::remove_dir_all(&x); }
    }

    #[test]
    fn a_draft_model_that_cannot_be_used_is_passed_over() {
        let models = temp_dir("drafts").join("models");
        let put = |folder: &str, name: &str, good: i32| {
            let d = models.join(folder);
            std::fs::create_dir_all(&d).unwrap();
            let p = d.join(name);
            write_gguf(&p, &[("good", M::Int(good))], &[T { name: "x", ty: F8, dims: &[4], data: &[1, 2, 3, 4] }]);
            p
        };
        let find = |folder: &str| draft_near(&models.join(folder), |n| n.starts_with("dflash-"), |g, _| g.int("good") == Some(1));
        put("a", "model.gguf", 0);
        put("a", "dflash-a.gguf", 0);
        assert_eq!(find("a"), None);
        // another folder's, then another one beside the model
        let far = put("b", "dflash-b.gguf", 1);
        assert_eq!(find("a"), Some(far));
        let near = put("a", "dflash-b.gguf", 1);
        assert_eq!(find("a"), Some(near.clone()));
        // `fits` knows which of them lie beside the model, and may take those as they are
        assert_eq!(draft_near(&models.join("a"), |n| n.starts_with("dflash-"), |_, beside| beside), Some(models.join("a").join("dflash-a.gguf")));
        assert_eq!(draft_near(&models.join("a"), |n| n.starts_with("dflash-"), |g, beside| !beside && g.int("good") == Some(1)), Some(models.join("b").join("dflash-b.gguf")));
        // one that cannot be read is not passed over in silence: loading it says what is wrong
        std::fs::write(models.join("a").join("dflash-0.gguf"), b"GGUF").unwrap();
        assert_eq!(find("a"), Some(models.join("a").join("dflash-0.gguf")));
        let _ = std::fs::remove_dir_all(models.parent().unwrap());
    }

    #[test]
    fn missing_path_does_not_select_its_neighbours() {
        let d = temp_dir("missing");
        File::create(d.join("mmproj-BF16.gguf")).unwrap();
        for name in ["UD-Q3_K_XL", "missing.gguf", "model-00001-of-00002.gguf"] {
            assert!(shards(&d.join(name)).is_err());
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn only_a_numbered_suffix_selects_other_files() {
        let d = temp_dir("pair-of-models");
        for name in ["model.gguf", "a-of-b.gguf", "a-00001-of-final.gguf"] {
            let p = d.join(name);
            File::create(&p).unwrap();
            assert_eq!(shards(&p).unwrap(), [p]);
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn numbered_parts_match_the_model_and_the_total() {
        let d = temp_dir("parts");
        let file = |name| { let p = d.join(name); File::create(&p).unwrap(); p };
        let a = file("mix-of-é-00001-of-00002.gguf");
        let b = file("mix-of-é-00002-of-00002.GGUF");
        file("mix-of-é-large-00001-of-00002.gguf");
        file("mix-of-é-00001-of-00003.gguf");
        file("mix-of-é-0000x-of-00002.gguf");
        assert_eq!(shards(&b).unwrap(), [a, b]);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn numbered_shards_unchanged() {
        let d = temp_dir("numbered");
        let a = d.join("qwen-00001-of-00002.gguf");
        let b = d.join("qwen-00002-of-00002.gguf");
        write_gguf(&a, &[], &[T { name: "a.weight", ty: F8, dims: &[4], data: &[1, 2, 3, 4] }]);
        write_gguf(&b, &[], &[T { name: "b.weight", ty: F8, dims: &[4], data: &[5, 6, 7, 8] }]);
        // as Unsloth splits Qwen4: the table alone in the second part, which is not a separate table for that
        let (m, n) = (d.join("split-00001-of-00002.gguf"), d.join("split-00002-of-00002.gguf"));
        write_gguf(&m, &[], &[T { name: "blk.0.weight", ty: F8, dims: &[4], data: &[1, 2, 3, 4] }]);
        write_gguf(&n, &[], &[T { name: "per_layer_token_embd.weight", ty: F8, dims: &[4], data: &[5, 6, 7, 8] }]);
        assert!(Gguf::open(&m).unwrap().tensor("per_layer_token_embd.weight").is_ok());
        for x in [&m, &n] { std::fs::remove_file(x).unwrap(); }
        let ple = d.join("qwen-PLE.gguf");
        write_gguf(&ple, &[], &[T { name: "per_layer_token_embd.weight", ty: F8, dims: &[4], data: &[9, 10, 11, 12] }]);
        File::create(d.join("qwen-00001-of-00003.gguf")).unwrap();
        assert_eq!(shards(&a).unwrap(), vec![a.clone(), b.clone()]);
        let g = Gguf::open(&a).unwrap();
        assert!(g.tensor("a.weight").is_ok() && g.tensor("b.weight").is_ok());
        assert!(g.tensor("per_layer_token_embd.weight").is_err());
        let _ = std::fs::remove_dir_all(&d);
    }
}
