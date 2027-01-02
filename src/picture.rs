// Pictures. Windows opens the file, the picture is cut into patches the way the model was trained, and the model's picture
// reader (a 30-layer transformer in a file of its own) turns every 28 x 28 pixels into the input of one token.
//
// The reader's weights stay in page-locked RAM by default, as in 0.6.5, and stream through the GPU layer by layer while a
// picture is read. If RAM is short (or when asked with --eyes-memory file), they stay in the file and stream from there; the
// page cache holds what fits and gives it back when RAM is short. No VRAM is taken from the experts for good.
use crate::gguf::{self, Aligned, Gguf};
use crate::hip::{self, Events, Ferry, Kernel, Module, Ptr, Stream};
use crate::mem;
use crate::nemochonk::model::H;
use std::collections::{hash_map::DefaultHasher, VecDeque};
#[cfg(windows)]
use std::ffi::c_void;
use std::hash::{Hash, Hasher};
use std::path::Path;
#[cfg(windows)]
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::sync::{Arc, Mutex, OnceLock};

/// Whose picture reader a picture is prepared for.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind { Nemo, Qwen, Muse, Deep, Gemma, Hy }
impl Kind {
    pub fn of(g: &Gguf) -> Option<Kind> { match g.meta.get("clip.projector_type").or(g.meta.get("clip.vision.projector_type")) { Some(gguf::Value::Str(s)) if s == b"pixtral" => Some(Kind::Nemo), Some(gguf::Value::Str(s)) if s == b"qwen3vl_merger" => Some(Kind::Qwen), Some(gguf::Value::Str(s)) if s == b"muse-glimmer-1.5" => Some(Kind::Muse), Some(gguf::Value::Str(s)) if s == b"deepseek41v" => Some(Kind::Deep), Some(gguf::Value::Str(s)) if s == b"gemma4v" => Some(Kind::Gemma), Some(gguf::Value::Str(s)) if s == b"hy_v4_flash" => Some(Kind::Hy), _ => None } }
    pub fn for_model(f: crate::tok::Family) -> Kind { match f { crate::tok::Family::Tekken => Kind::Nemo, crate::tok::Family::Qwen => Kind::Qwen, crate::tok::Family::Muse => Kind::Muse, crate::tok::Family::DeepSeek => Kind::Deep, crate::tok::Family::Gemma => Kind::Gemma, crate::tok::Family::Hy4 => Kind::Hy } }
}
/// Where a picture reader's weights live: in RAM by default, or in the file when RAM is short. `--eyes-memory` can force either.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum EyesMemory { Auto, Ram, File }
impl EyesMemory {
    pub fn parse(s: &str) -> Result<EyesMemory, String> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(EyesMemory::Auto),
            "ram" => Ok(EyesMemory::Ram),
            "file" | "disk" => Ok(EyesMemory::File),
            _ => Err(format!("--eyes-memory {s}: it is auto, ram or file")),
        }
    }
    /// Whether to keep the reader in RAM; `auto` leaves 512 MiB free besides its size.
    pub fn in_ram(self, need: usize) -> bool { self.in_ram_with(need, crate::win::free_ram()) }
    pub fn in_ram_with(self, need: usize, free: Option<usize>) -> bool {
        match self {
            EyesMemory::Ram => true,
            EyesMemory::File => false,
            EyesMemory::Auto => free.is_none_or(|free| free >= need.saturating_add(RAM_SPARE)),
        }
    }
    pub fn say(self, need: usize, ram: bool) {
        let gib = need as f64 / (1u64 << 30) as f64;
        if ram { crate::logging::info_err(format!("picture reader in RAM ({gib:.1} GiB)")); }
        else if self == EyesMemory::Auto { crate::logging::warn(format!("RAM is short: picture reader ({gib:.1} GiB) is read from the file on demand")); }
        else { crate::logging::info_err(format!("picture reader ({gib:.1} GiB) is read from the file on demand")); }
    }
}
const RAM_SPARE: usize = 512 << 20;
/// Fills piece `i` of a reader's weights, in the order its kernels read them: a layer, or after the last one all that comes behind the layers.
type Fill = Box<dyn Fn(&Gguf, usize, &mut [u8], &mut Aligned) -> Result<(), String> + Send + Sync>;
enum Home { Ram { w: *mut u8, locked: bool }, File { g: Gguf, piece: Vec<u8>, buf: Aligned } }
/// A reader's weights, wherever `EyesMemory` puts them: `layers` pieces of `layer` bytes, then one of `tail`.
pub struct Weights { home: Home, fill: Fill, layers: usize, layer: usize, tail: usize }
impl Weights {
    pub fn load(file: &Path, memory: EyesMemory, [layers, layer, tail]: [usize; 3], fill: Fill) -> Result<Weights, String> {
        let size = (layers * layer + tail).next_multiple_of(4096);
        let mut w = if memory.in_ram(size) { mem::big_host(size) } else { Err(String::new()) };
        if let (Err(e), EyesMemory::Ram) = (&w, memory) { return Err(e.clone()); }
        let home = match &mut w {
            Ok(w) => {
                let (g, locked) = (Gguf::open(file)?, mem::lock(*w, 1, size, 256 << 20) == 1);
                let (next, err, to) = (AtomicUsize::new(0), Mutex::new(None), *w as usize);
                std::thread::scope(|s| for _ in 0..8 {
                    s.spawn(|| {
                        let mut buf = Aligned::new();
                        loop {
                            let i = next.fetch_add(1, Relaxed);
                            if i > layers { break; }
                            let piece = unsafe { std::slice::from_raw_parts_mut((to + i * layer) as *mut u8, if i < layers { layer } else { tail }) };
                            if let Err(e) = fill(&g, i, piece, &mut buf) { *err.lock().unwrap() = Some(e); break; }
                        }
                    });
                });
                if let Some(e) = err.into_inner().unwrap() { return Err(e); }
                Home::Ram { w: *w, locked }
            }
            Err(_) => Home::File { g: Gguf::open_cached(file)?, piece: vec![0; layer.max(tail)], buf: Aligned::new() },
        };
        memory.say(size, w.is_ok());
        Ok(Weights { home, fill, layers, layer, tail })
    }
    /// Sends piece `i` to `to`. If reading it from the file fails, both streams have come to rest when the error is returned.
    pub fn send(&mut self, i: usize, to: Ptr, main: &Stream, copy: &Stream, ferry: &Ferry) -> Result<(), String> {
        let n = if i < self.layers { self.layer } else { self.tail };
        match &mut self.home {
            Home::Ram { w, locked } => {
                let from = unsafe { w.add(i * self.layer) };
                if *locked { copy.copy_h2d(to, from, n) } else { ferry.copy_h2d(copy, to, from, n) }
            }
            Home::File { g, piece, buf } => {
                if let Err(e) = (self.fill)(g, i, &mut piece[..n], buf) { main.sync(); copy.sync(); return Err(e); }
                ferry.copy_h2d(copy, to, piece.as_ptr(), n);
            }
        }
        Ok(())
    }
}
/// A model's picture reader. It borrows VRAM and streams its weights from RAM or, if RAM is short, from the file only while it reads.
pub trait Reader: Sized {
    /// Muse's, DeepSeek's and Gemma's are always in RAM.
    fn load(file: &Path, memory: EyesMemory) -> Result<Self, String>;
    /// VRAM needed to read this picture.
    fn room(p: &Picture) -> usize;
    /// Reads the picture, using the VRAM from `at` on.
    fn read(&mut self, pic: &Picture, at: Ptr, main: Stream, copy: Stream, ferry: &Ferry) -> Result<(), String>;
}

pub const QWEN_PATCH: usize = 16;
const QWEN_CELL: usize = 32;
pub const HY_PATCH: usize = 16;
pub const HY_CELL: usize = 32;
const HY_MIN_PIXELS: usize = 4096;
const HY_MAX_PIXELS: usize = 4_194_304;
pub const MUSE_PATCH: usize = 14;
const MUSE_CELL: usize = 28;
const MUSE_TOKENS: usize = 4096; // the most one picture gets
pub const DEEP_PATCH: usize = 14;
pub const DEEP_FOLD: usize = 3; // patches of a token, across and down
const DEEP_TOKENS: usize = 1024; // the most one picture gets, with its marks
const DEEP_PIXELS: f64 = 295936.0; // smaller pictures are enlarged
pub const GEMMA_PATCH: usize = 16;
pub const GEMMA_FOLD: usize = 3; // patches of a token, across and down
/// The most tokens a picture gets with Gemma 4, one of GEMMA_SIZES: every picture is brought to about this many. --picture-tokens
pub static GEMMA_TOKENS: AtomicUsize = AtomicUsize::new(280);
pub const GEMMA_SIZES: [usize; 5] = [70, 140, 280, 560, 1120];
/// Pixels a picture has for Qwen4. The model itself would take up to four times the most, 16,384 tokens for one picture.
const QWEN_PIXELS: (usize, usize) = (65536, 4096 * QWEN_CELL * QWEN_CELL);

const PATCH: usize = 14;
const CELL: usize = 28; // pixels of one token: 2 x 2 patches
const LONGEST: usize = 1540;
const MAX_PIXELS: usize = 120_000_000;
const D: usize = 2048;
const F: usize = 6144;
const HEADS: usize = 16;
const HD: usize = 128;
const LAYERS: usize = 30;
const PX: usize = 3 * PATCH * PATCH;
const QUERIES: usize = 256; // patches per attention batch
const PART: usize = 1024; // patches they look at per workgroup
const MLP: usize = 2048; // patches per pass of the wide layers
const MEAN: [f32; 3] = [0.48145467, 0.4578275, 0.40821072];
const STD: [f32; 3] = [0.26862955, 0.2613026, 0.2757771];

pub struct Rgb { pub w: usize, pub h: usize, pub px: Vec<u8> }

// ---------------------------------------------------------------- opening the file (Windows Imaging Component)
#[cfg(windows)]
mod opening {
use super::*;
type Com = *mut *const usize; // an object starts with the address of its table of functions
#[repr(C)] #[derive(Clone, Copy)] struct Guid(u32, u16, u16, [u8; 8]);
#[link(name = "ole32")]
extern "system" {
    fn CoInitializeEx(r: *mut c_void, kind: u32) -> i32;
    fn CoCreateInstance(class: *const Guid, outer: *mut c_void, ctx: u32, id: *const Guid, out: *mut Com) -> i32;
    fn PropVariantClear(v: *mut c_void) -> i32;
}
const FACTORY: Guid = Guid(0xcacaf262, 0x9370, 0x4615, [0xa1, 0x3b, 0x9f, 0x55, 0x39, 0xda, 0x4c, 0x0a]);
const I_FACTORY: Guid = Guid(0xec5ec8a9, 0xc395, 0x4314, [0x9c, 0x77, 0x54, 0xd7, 0xa9, 0x35, 0xff, 0x70]);
const BGRA: Guid = Guid(0x6fddc324, 0x4e03, 0x4bfe, [0xb1, 0x85, 0x3d, 0x77, 0x76, 0x8d, 0xc9, 0x0f]);
struct Obj(Com);
impl Drop for Obj { fn drop(&mut self) { if !self.0.is_null() { call!(self.0, 2); } } }
macro_rules! call { ($o:expr, $slot:expr $(, $a:expr => $t:ty)*) => { unsafe { let o: Com = $o; std::mem::transmute::<usize, unsafe extern "system" fn(Com $(, $t)*) -> i32>(*(*o).add($slot))(o $(, $a)*) } } }
use call;

/// Any format Windows knows: PNG, JPEG, WebP, GIF (first frame), BMP, TIFF, and HEIC where its codec is installed.
pub fn open(data: &[u8]) -> Result<Rgb, String> {
    let ck = |r: i32, what: &str| if r < 0 { Err(format!("the picture cannot be opened: {what} (Windows error {r:#x})")) } else { Ok(()) };
    if data.is_empty() || data.len() > u32::MAX as usize { return Err("the picture is empty or too large".into()); }
    unsafe { CoInitializeEx(null_mut(), 0) };
    let (mut f, mut s, mut d, mut p, mut c) = (Obj(null_mut()), Obj(null_mut()), Obj(null_mut()), Obj(null_mut()), Obj(null_mut()));
    ck(unsafe { CoCreateInstance(&FACTORY, null_mut(), 1, &I_FACTORY, &mut f.0) }, "no imaging component")?;
    ck(call!(f.0, 14, &mut s.0 => *mut Com), "no stream")?;
    ck(call!(s.0, 16, data.as_ptr() => *const u8, data.len() as u32 => u32), "no stream")?;
    ck(call!(f.0, 4, s.0 => Com, null() => *const Guid, 0 => u32, &mut d.0 => *mut Com), "its format is unknown or damaged")?;
    ck(call!(d.0, 13, 0 => u32, &mut p.0 => *mut Com), "it has no frame")?;
    let (mut w, mut h) = (0u32, 0u32);
    ck(call!(p.0, 3, &mut w => *mut u32, &mut h => *mut u32), "its size is unknown")?;
    let (w, h) = (w as usize, h as usize);
    if w == 0 || h == 0 || w.saturating_mul(h) > MAX_PIXELS { return Err(format!("a picture of {w} x {h} pixels is not supported")); }
    ck(call!(f.0, 10, &mut c.0 => *mut Com), "no converter")?;
    ck(call!(c.0, 8, p.0 => Com, &BGRA => *const Guid, 0 => u32, null_mut() => *mut c_void, 0.0 => f64, 0 => u32), "its colours cannot be converted")?;
    let mut px = vec![0u8; w * h * 4];
    ck(call!(c.0, 7, null() => *const c_void, (w * 4) as u32 => u32, px.len() as u32 => u32, px.as_mut_ptr() => *mut u8), "it is damaged")?;
    // clear parts become white, as in the model's own preparation
    let rgb = |x: usize, y: usize| { let p = &px[(y * w + x) * 4..][..4]; let a = p[3] as u32; [p[2], p[1], p[0]].map(|c| ((c as u32 * a + 255 * (255 - a) + 127) / 255) as u8) };
    let turn = orientation(p.0);
    let (ow, oh) = if turn >= 5 { (h, w) } else { (w, h) };
    let mut out = Vec::with_capacity(w * h * 3);
    for y in 0..oh { for x in 0..ow {
        out.extend(match turn { 2 => rgb(w - 1 - x, y), 3 => rgb(w - 1 - x, h - 1 - y), 4 => rgb(x, h - 1 - y), 5 => rgb(y, x), 6 => rgb(y, h - 1 - x), 7 => rgb(w - 1 - y, h - 1 - x), 8 => rgb(w - 1 - y, x), _ => rgb(x, y) });
    } }
    Ok(Rgb { w: ow, h: oh, px: out })
}
/// How a camera was held (EXIF, 1 to 8); photos are stored unturned.
fn orientation(frame: Com) -> u16 {
    let mut m = Obj(null_mut());
    if call!(frame, 8, &mut m.0 => *mut Com) < 0 || m.0.is_null() { return 1; }
    let name: Vec<u16> = "/app1/ifd/{ushort=274}\0".encode_utf16().collect();
    let mut v = [0u64; 3]; // PROPVARIANT: type, then the value 8 bytes on
    if call!(m.0, 5, name.as_ptr() => *const u16, v.as_mut_ptr() => *mut u64) < 0 { return 1; }
    let r = if v[0] as u16 == 18 { v[1] as u16 } else { 1 };
    unsafe { PropVariantClear(v.as_mut_ptr() as _) };
    r
}

}

#[cfg(not(windows))]
mod opening {
    use super::*;
    // Linux has no Windows Imaging Component. Python 3 with Pillow opens PNG, JPEG, WebP, GIF (first frame), BMP and TIFF,
    // and applies the EXIF orientation the WIC path read itself.
    const DECODER: &str = r#"
import sys, io, struct
try:
    from PIL import Image, ImageOps
except Exception as e:
    print("no Pillow: %s" % e, file=sys.stderr); sys.exit(3)
try:
    im = Image.open(io.BytesIO(sys.stdin.buffer.read()))
    im.load()
    im = ImageOps.exif_transpose(im)
    if im.mode != "RGBA":
        im = im.convert("RGBA")
    sys.stdout.buffer.write(struct.pack("<II", im.width, im.height) + im.tobytes())
except Exception as e:
    print("%s" % e, file=sys.stderr); sys.exit(2)
"#;

    /// Any format Pillow knows: PNG, JPEG, WebP, GIF (first frame), BMP, TIFF; the orientation tag is applied.
    pub fn open(data: &[u8]) -> Result<Rgb, String> {
        if data.is_empty() || data.len() > u32::MAX as usize { return Err("the picture is empty or too large".into()); }
        use std::io::Write;
        use std::process::{Command, Stdio};
        let mut child = Command::new("python3").args(["-c", DECODER]).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()
            .map_err(|e| format!("the picture decoder is not available: {e}"))?;
        let fed = child.stdin.take().unwrap().write_all(data); // fails if Python stops early, and then says why below
        let out = child.wait_with_output().map_err(|e| format!("the picture cannot be opened: {e}"))?;
        if !out.status.success() {
            return Err(format!("the picture cannot be opened: {}", String::from_utf8_lossy(&out.stderr).trim()));
        }
        fed.map_err(|e| format!("the picture cannot be opened: {e}"))?;
        let o = out.stdout;
        if o.len() < 8 { return Err("the picture cannot be opened: no answer".into()); }
        let (w, h) = (u32::from_le_bytes(o[0..4].try_into().unwrap()) as usize, u32::from_le_bytes(o[4..8].try_into().unwrap()) as usize);
        if w == 0 || h == 0 || w.saturating_mul(h) > MAX_PIXELS { return Err(format!("a picture of {w} x {h} pixels is not supported")); }
        let px = &o[8..];
        if px.len() < w * h * 4 { return Err("the picture is damaged".into()); }
        // clear parts become white, as in the model's own preparation
        let rgb = |x: usize, y: usize| { let p = &px[(y * w + x) * 4..][..4]; let a = p[3] as u32; [p[0], p[1], p[2]].map(|c| ((c as u32 * a + 255 * (255 - a) + 127) / 255) as u8) };
        let mut out = Vec::with_capacity(w * h * 3);
        for y in 0..h { for x in 0..w { out.extend(rgb(x, y)); } }
        Ok(Rgb { w, h, px: out })
    }
}

pub use opening::open;

pub fn base64(s: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(s.len() / 4 * 3);
    let (mut v, mut n) = (0u32, 0);
    for b in s.bytes() {
        let x = match b { b'A'..=b'Z' => b - b'A', b'a'..=b'z' => b - b'a' + 26, b'0'..=b'9' => b - b'0' + 52, b'+' | b'-' => 62, b'/' | b'_' => 63, b'=' | b'\n' | b'\r' | b' ' => continue, _ => return Err("the picture's base64 text is damaged".into()) };
        v = v << 6 | x as u32;
        n += 6;
        if n >= 8 { n -= 8; out.push((v >> n) as u8); }
    }
    Ok(out)
}

/// The picture behind a data: URL (or bare base64).
pub fn from_url(kind: Kind, url: &str) -> Result<Arc<Picture>, String> {
    if url.starts_with("http:") || url.starts_with("https:") || url.starts_with("file:") { return Err("pictures must come along as a data: URL; this server does not fetch links".into()); }
    let data = match url.strip_prefix("data:") { None => url, Some(d) => match d.split_once(',') { Some((head, d)) if head.ends_with(";base64") => d, _ => return Err("a data: URL of a picture must be in base64".into()) } };
    let mut h = DefaultHasher::new();
    data.hash(&mut h);
    Ok(Arc::new(Picture::new(kind, h.finish(), &open(&base64(data)?)?)?))
}
/// The latest pictures. Clients send all pictures of a chat again with every message.
#[derive(Default)]
pub struct Album(Mutex<VecDeque<(u64, usize, Arc<Picture>)>>);
impl Album {
    pub fn get(&self, kind: Kind, url: &str) -> Result<Arc<Picture>, String> {
        let mut h = DefaultHasher::new();
        url.hash(&mut h);
        let key = (h.finish(), url.len());
        if let Some(p) = { let mut a = self.0.lock().unwrap(); let i = a.iter().position(|x| (x.0, x.1) == key); i.map(|i| { let x = a.remove(i).unwrap(); let p = x.2.clone(); a.push_back(x); p }) } { return Ok(p); }
        let p = from_url(kind, url)?;
        let mut a = self.0.lock().unwrap();
        a.push_back((key.0, key.1, p.clone()));
        if a.len() > 32 { a.pop_front(); }
        Ok(p)
    }
}

// ---------------------------------------------------------------- picture -> patches
/// Width and height in tokens.
fn grid(w: usize, h: usize) -> (usize, usize) {
    let ratio = w.max(h) as f64 / LONGEST as f64;
    let fit = |x: usize| if ratio > 1.0 { ((x as f64 / ratio).round_ties_even() as usize).max(1) } else { x };
    (fit(w).div_ceil(CELL), fit(h).div_ceil(CELL))
}
/// Cubic weights of four neighbours for every output pixel, as OpenCV has them.
fn cubic(from: usize, to: usize) -> Vec<([usize; 4], [f32; 4])> {
    const A: f32 = -0.75;
    (0..to).map(|i| {
        let pos = ((i as f64 + 0.5) * (from as f64 / to as f64) - 0.5) as f32;
        let base = pos.floor();
        let (x, y) = (pos - base, 1.0 - (pos - base));
        let w = [A * x * y * y, ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0, ((A + 2.0) * y - (A + 3.0)) * y * y + 1.0];
        (std::array::from_fn(|j| (base as i64 + j as i64 - 1).clamp(0, from as i64 - 1) as usize), [w[0], w[1], w[2], 1.0 - w[0] - w[1] - w[2]])
    }).collect()
}
/// Resized, normalized and cut up: for each patch 3 colours x 14 rows x 14 columns.
fn patches(img: &Rgb, gw: usize, gh: usize) -> Vec<f32> {
    let (w, h) = (gw * CELL, gh * CELL);
    let (cols, rows) = (cubic(img.w, w), cubic(img.h, h));
    let mut out = vec![0f32; w / PATCH * (h / PATCH) * PX];
    let one_to_one = (w, h) == (img.w, img.h);
    each_chunk(&mut out, w / PATCH * PX, |py, band| {
        for dy in 0..PATCH {
            let row = &rows[py * PATCH + dy];
            for (x, col) in cols.iter().enumerate() {
                let mut c = [0f32; 3];
                if one_to_one { let p = ((py * PATCH + dy) * w + x) * 3; for k in 0..3 { c[k] = img.px[p + k] as f32; } }
                else { for j in 0..4 { for i in 0..4 { let (p, f) = ((row.0[j] * img.w + col.0[i]) * 3, col.1[i] * row.1[j]); for k in 0..3 { c[k] += img.px[p + k] as f32 * f; } } } }
                for k in 0..3 { band[x / PATCH * PX + (k * PATCH + dy) * PATCH + x % PATCH] = (c[k] / 255.0 - MEAN[k]) / STD[k]; }
            }
        }
    });
    out
}
/// Runs `f` on equal pieces of `v` on several threads.
pub fn each_chunk<T: Send>(v: &mut [T], size: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let work = Mutex::new(v.chunks_mut(size).enumerate());
    std::thread::scope(|s| for _ in 0..12 { s.spawn(|| loop { let x = work.lock().unwrap().next(); match x { Some((i, c)) => f(i, c), None => break } }); });
}

/// Qwen4: width and height in tokens. Whole cells, about the same shape, not too few and not too many pixels.
fn qwen_grid(w: usize, h: usize) -> Result<(usize, usize), String> {
    if w.max(h) > 200 * w.min(h) { return Err(format!("a picture of {w} x {h} pixels is too narrow")); }
    let (fw, fh, c) = (w as f64, h as f64, QWEN_CELL as f64);
    let near = |x: f64| ((x / c).round_ties_even() as usize).max(1);
    let (gw, gh) = (near(fw), near(fh));
    let px = gw * gh * QWEN_CELL * QWEN_CELL;
    Ok(if px > QWEN_PIXELS.1 {
        let by = (fw * fh / QWEN_PIXELS.1 as f64).sqrt();
        (((fw / by / c).floor() as usize).max(1), ((fh / by / c).floor() as usize).max(1))
    } else if px < QWEN_PIXELS.0 {
        let by = (QWEN_PIXELS.0 as f64 / (fw * fh)).sqrt();
        ((fw * by / c).ceil() as usize, (fh * by / c).ceil() as usize)
    } else { (gw, gh) })
}
/// Muse: width and height in tokens. No more pixels than the picture has, and of the four nearest grids the one most like it in shape.
fn muse_grid(w: usize, h: usize) -> (usize, usize) {
    let (mut fh, mut fw) = (h as f64 / MUSE_CELL as f64, w as f64 / MUSE_CELL as f64);
    let ratio = fw / fh;
    if fh * fw > MUSE_TOKENS as f64 { fh = (MUSE_TOKENS as f64 / ratio).sqrt(); fw = fh * ratio; }
    let mut best: Option<(f64, usize, usize)> = None;
    for a in [fh.floor(), fh.ceil()] { for b in [fw.floor(), fw.ceil()] {
        let (gh, gw, off) = (a as usize, b as usize, (a / b - h as f64 / w as f64).abs());
        if gh < 1 || gw < 1 || gh * gw > MUSE_TOKENS { continue; }
        if best.is_none_or(|x| off < x.0 || off == x.0 && gh * gw > x.1 * x.2) { best = Some((off, gw, gh)); }
    } }
    best.map_or(((fw.round_ties_even() as usize).max(1), (fh.round_ties_even() as usize).max(1)), |x| (x.1, x.2))
}
/// DeepSeek: width and height in patches, as its own preparation finds them.
fn deep_grid(w: usize, h: usize) -> (usize, usize) {
    let (mut w, mut h) = (w as f64, h as f64);
    if w * h < DEEP_PIXELS { let by = (DEEP_PIXELS / (w * h)).sqrt(); (w, h) = ((w * by).floor().max(1.0), (h * by).floor().max(1.0)); }
    let (p, cell) = (DEEP_PATCH as f64, (DEEP_PATCH * DEEP_FOLD) as f64);
    let (gw, gh) = ((w / p).ceil() as usize, (h / p).ceil() as usize);
    if deep_tokens(gw.div_ceil(DEEP_FOLD), gh.div_ceil(DEEP_FOLD)) <= DEEP_TOKENS { return (gw, gh); }
    let r = h / w;
    let mw = ((DEEP_TOKENS - 2) as f64 / r + 0.25).sqrt() - 0.5;
    let mh = mw * r;
    if mw < 1.0 { return (DEEP_FOLD, (DEEP_TOKENS - 2) / 2 * DEEP_FOLD); }
    if mh < 1.0 { return ((DEEP_TOKENS - 3) * DEEP_FOLD, DEEP_FOLD); }
    let by = (mw.floor() * cell / w).min(mh.floor() * cell / h);
    (((w * by / p).floor() as usize).max(1), ((h * by / p).floor() as usize).max(1))
}
/// Gemma: width and height in tokens, as its own preparation finds them: the picture's shape with as many pixels as `most` tokens have, small ones are
/// enlarged; what is left over at the edges is squeezed in.
fn gemma_grid(w: usize, h: usize, most: usize) -> (usize, usize) {
    let cell = (GEMMA_PATCH * GEMMA_FOLD) as f64;
    let by = ((most as f64 * cell * cell) / (w as f64 * h as f64)).sqrt();
    match ((by * w as f64 / cell).floor() as usize, (by * h as f64 / cell).floor() as usize) {
        (0, _) => (1, (h / w).clamp(1, most)),
        (_, 0) => ((w / h).clamp(1, most), 1),
        x => x,
    }
}
/// A mark before the picture, one after each row, and one behind it.
fn deep_tokens(gw: usize, gh: usize) -> usize { gh * (gw + 1) + 2 }
/// The picture in its own shape in the middle, grey beside it.
fn deep_patches(img: &Rgb, gw: usize, gh: usize) -> Vec<f32> {
    let (w, h) = (gw * DEEP_PATCH, gh * DEEP_PATCH);
    let (own, want) = (img.w as f64 / img.h as f64, w as f64 / h as f64);
    let (mut iw, mut ih) = (w, h);
    if own > want { ih = ((img.h as f64 / img.w as f64 * w as f64).round_ties_even() as usize).clamp(1, h); }
    if own < want { iw = ((img.w as f64 / img.h as f64 * h as f64).round_ties_even() as usize).clamp(1, w); }
    let px = resize(img, iw, ih, false);
    if (iw, ih) == (w, h) { return cut::<DEEP_PATCH>(&px, w, h); }
    let (x, y) = (((w - iw) as f64 * 0.5).round_ties_even() as usize, ((h - ih) as f64 * 0.5).round_ties_even() as usize);
    let mut all = vec![127u8; w * h * 3];
    for (r, row) in px.chunks_exact(iw * 3).enumerate() { all[((y + r) * w + x) * 3..][..iw * 3].copy_from_slice(row); }
    cut::<DEEP_PATCH>(&all, w, h)
}
/// The cubic filter of the Python imaging library, which Qwen4 was trained with, or its Lanczos filter, for Muse: shrinking averages over all the pixels that
/// end up in one. For every output pixel the first input pixel and the weights from there on.
fn smooth(from: usize, to: usize, lanczos: bool) -> Vec<(usize, Vec<f32>)> {
    let scale = from as f64 / to as f64;
    let wide = scale.max(1.0);
    let sinc = |x: f64| if x == 0.0 { 1.0 } else { (x * std::f64::consts::PI).sin() / (x * std::f64::consts::PI) };
    let reach = if lanczos { 3.0 } else { 2.0 };
    let f = |x: f64| { let x = x.abs(); if lanczos { if x < 3.0 { sinc(x) * sinc(x / 3.0) } else { 0.0 } } else if x < 1.0 { (1.5 * x - 2.5) * x * x + 1.0 } else if x < 2.0 { ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0 } else { 0.0 } };
    (0..to).map(|i| {
        let mid = (i as f64 + 0.5) * scale;
        let (a, b) = (((mid - reach * wide + 0.5) as i64).max(0) as usize, ((mid + reach * wide + 0.5) as usize).min(from));
        let w: Vec<f64> = (a..b).map(|x| f((x as f64 + 0.5 - mid) / wide)).collect();
        let sum: f64 = w.iter().sum();
        (a, w.iter().map(|x| (x / sum) as f32).collect())
    }).collect()
}
/// First the rows, then the columns, whole colour values after each, as in that library.
fn resize(img: &Rgb, w: usize, h: usize, lanczos: bool) -> Vec<u8> {
    let whole = |v: f32| (v + 0.5).clamp(0.0, 255.0) as u8;
    let mut wide = vec![0u8; w * img.h * 3];
    if w == img.w { wide.copy_from_slice(&img.px); } else {
        let cols = smooth(img.w, w, lanczos);
        each_chunk(&mut wide, w * 3, |y, out| for (o, (a, f)) in out.chunks_mut(3).zip(&cols) {
            let mut c = [0f32; 3];
            for (p, f) in img.px[(y * img.w + a) * 3..].chunks(3).zip(f) { for k in 0..3 { c[k] += p[k] as f32 * f; } }
            for k in 0..3 { o[k] = whole(c[k]); }
        });
    }
    if h == img.h { return wide; }
    let rows = smooth(img.h, h, lanczos);
    let mut out = vec![0u8; w * h * 3];
    each_chunk(&mut out, w * 3, |y, out| {
        let (a, f) = &rows[y];
        let mut sum = vec![0f32; w * 3];
        for (i, f) in f.iter().enumerate() { for (s, p) in sum.iter_mut().zip(&wide[(a + i) * w * 3..]) { *s += *p as f32 * f; } }
        for (o, s) in out.iter_mut().zip(&sum) { *o = whole(*s); }
    });
    out
}
/// 2 x 2 patches make a cell. For Qwen4 and Muse.
fn even_patches<const P: usize>(img: &Rgb, gw: usize, gh: usize, lanczos: bool) -> Vec<f32> { let (w, h) = (gw * 2 * P, gh * 2 * P); cut::<P>(&resize(img, w, h, lanczos), w, h) }
/// For each patch 3 colours x P rows x P columns, from -1 to 1.
fn cut<const P: usize>(px: &[u8], w: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0f32; w * h * 3];
    each_chunk(&mut out, w * P * 3, |py, band| for dy in 0..P { for x in 0..w { for k in 0..3 {
        band[x / P * (3 * P * P) + (k * P + dy) * P + x % P] = (px[((py * P + dy) * w + x) * 3 + k] as f32 / 255.0 - 0.5) / 0.5;
    } } });
    out
}

/// Hy4's dynamic size: align to 32, between 4,096 and 4,194,304 pixels, ties to even, as mtmd-image.cpp.
fn hy_grid(w: usize, h: usize) -> Result<(usize, usize), String> {
    if w == 0 || h == 0 { return Err("the picture has no pixels".into()); }
    const A: f32 = HY_CELL as f32;
    let (fw, fh) = (w as f32, h as f32);
    let round_by = |x: f32| -> usize { (((x / A).round_ties_even() as i64) * HY_CELL as i64).max(HY_CELL as i64) as usize };
    let ceil_by = |x: f32| -> usize { ((x / A).ceil() as i64 * HY_CELL as i64).max(HY_CELL as i64) as usize };
    let floor_by = |x: f32| -> usize { ((x / A).floor() as i64 * HY_CELL as i64).max(HY_CELL as i64) as usize };
    let (mut wb, mut hb) = (round_by(fw), round_by(fh));
    if (hb as u64) * (wb as u64) > HY_MAX_PIXELS as u64 {
        let beta = (fw * fh / HY_MAX_PIXELS as f32).sqrt();
        wb = floor_by(fw / beta); hb = floor_by(fh / beta);
    } else if (hb as u64) * (wb as u64) < HY_MIN_PIXELS as u64 {
        let beta = (HY_MIN_PIXELS as f32 / (fw * fh)).sqrt();
        wb = ceil_by(fw * beta); hb = ceil_by(fh * beta);
    }
    // the short edge may have been raised to 32, so cut the long edge to the pixel limit
    if (hb as u64) * (wb as u64) > HY_MAX_PIXELS as u64 {
        if wb > hb { wb = (HY_MAX_PIXELS / hb / HY_CELL * HY_CELL).max(HY_CELL); }
        else { hb = (HY_MAX_PIXELS / wb / HY_CELL * HY_CELL).max(HY_CELL); }
    }
    Ok((wb / HY_CELL, hb / HY_CELL))
}

/// Pillow-compatible separable bicubic resize with 22-bit fixed-point weights, as mtmd-image.cpp.
fn hy_resize(img: &Rgb, tw: usize, th: usize) -> Vec<u8> {
    const P: i32 = 22;
    fn filter(mut x: f64) -> f64 {
        if x < 0.0 { x = -x; }
        if x < 1.0 { ((-0.5 + 2.0) * x - (-0.5 + 3.0)) * x * x + 1.0 }
        else if x < 2.0 { (((x - 5.0) * x + 8.0) * x - 4.0) * -0.5 }
        else { 0.0 }
    }
    // (first input pixel, count, fixed-point weights per output pixel)
    fn coeffs(in_size: usize, out_size: usize) -> (usize, Vec<(usize, usize, Vec<i32>)>) {
        let scale = in_size as f64 / out_size as f64;
        let filterscale = scale.max(1.0);
        let support = 2.0 * filterscale;
        let ksize = (support.ceil() as i32) * 2 + 1;
        let ss = 1.0 / filterscale;
        let fxp = (1i64 << P) as f64;
        let mut all = Vec::with_capacity(out_size);
        for xx in 0..out_size {
            let center = (xx as f64 + 0.5) * scale;
            let mut xmin = (center - support + 0.5) as i32;
            if xmin < 0 { xmin = 0; }
            let mut xmax = (center + support + 0.5) as i32;
            if xmax > in_size as i32 { xmax = in_size as i32; }
            let cnt = (xmax - xmin).max(0) as usize;
            let mut pre = vec![0f64; ksize as usize];
            let mut ww = 0.0;
            for x in 0..cnt {
                let w = filter((x as f64 + xmin as f64 - center + 0.5) * ss);
                pre[x] = w; ww += w;
            }
            if ww != 0.0 { for w in pre.iter_mut().take(cnt) { *w /= ww; } }
            let weights: Vec<i32> = (0..cnt).map(|i| {
                let v = pre[i];
                let rounded = v * fxp + if v < 0.0 { -0.5 } else { 0.5 };
                rounded as i32
            }).collect();
            all.push((xmin as usize, cnt, weights));
        }
        (ksize as usize, all)
    }
    let clip8 = |v: i64| -> u8 { v.clamp(0, 255) as u8 };
    let (sw, sh) = (img.w, img.h);
    let mut mid = vec![0u8; tw * sh * 3];
    if tw == sw {
        mid.copy_from_slice(&img.px);
    } else {
        let (_, cols) = coeffs(sw, tw);
        each_chunk(&mut mid, tw * 3, |y, row| {
            for (xx, (xmin, cnt, k)) in cols.iter().enumerate() {
                let p = &img.px[(y * sw + *xmin) * 3..];
                let (mut r, mut g, mut b) = (1i64 << (P - 1), 1i64 << (P - 1), 1i64 << (P - 1));
                for x in 0..*cnt { let w = k[x] as i64; r += p[x * 3] as i64 * w; g += p[x * 3 + 1] as i64 * w; b += p[x * 3 + 2] as i64 * w; }
                row[xx * 3] = clip8(r >> P); row[xx * 3 + 1] = clip8(g >> P); row[xx * 3 + 2] = clip8(b >> P);
            }
        });
    }
    if th == sh { return mid; }
    let (_, rows) = coeffs(sh, th);
    let mut out = vec![0u8; tw * th * 3];
    each_chunk(&mut out, tw * 3, |y, row| {
        let (ymin, cnt, k) = &rows[y];
        let mut acc = vec![1i64 << (P - 1); tw * 3];
        for j in 0..*cnt {
            let src = &mid[((ymin + j) * tw * 3)..][..tw * 3];
            let w = k[j] as i64;
            for (a, s) in acc.iter_mut().zip(src) { *a += *s as i64 * w; }
        }
        for (o, a) in row.iter_mut().zip(&acc) { *o = clip8(a >> P); }
    });
    out
}

/// Hy4 patches: resized to multiples of 32 pixels, normalized to [-1, 1], laid out for the patch projection.
fn hy_patches(w: usize, h: usize, px: Vec<u8>) -> Vec<f32> { cut::<HY_PATCH>(&px, w, h) }

/// A picture on its way to the model.
/// `gw` x `gh` tokens, made of `fine.0` x `fine.1` patches.
pub struct Picture { pub kind: Kind, pub id: u64, pub gw: usize, pub gh: usize, pub fine: (usize, usize), patches: Mutex<Vec<f32>>, seen: OnceLock<Vec<f32>> }
impl Picture {
    /// `id` stands for the picture's content: the same picture must always get the same one.
    pub fn new(kind: Kind, id: u64, img: &Rgb) -> Result<Picture, String> {
        if kind == Kind::Gemma {
            let (gw, gh) = gemma_grid(img.w, img.h, GEMMA_TOKENS.load(Relaxed));
            let (w, h) = (gw * GEMMA_FOLD * GEMMA_PATCH, gh * GEMMA_FOLD * GEMMA_PATCH);
            return Ok(Picture { kind, id, gw, gh, fine: (gw * GEMMA_FOLD, gh * GEMMA_FOLD), patches: Mutex::new(cut::<GEMMA_PATCH>(&resize(img, w, h, false), w, h)), seen: OnceLock::new() });
        }
        if kind == Kind::Deep {
            let (w, h) = deep_grid(img.w, img.h);
            return Ok(Picture { kind, id, gw: w.div_ceil(DEEP_FOLD), gh: h.div_ceil(DEEP_FOLD), fine: (w, h), patches: Mutex::new(deep_patches(img, w, h)), seen: OnceLock::new() });
        }
        let (gw, gh) = match kind {
            Kind::Nemo => grid(img.w, img.h),
            Kind::Qwen => qwen_grid(img.w, img.h)?,
            Kind::Muse => muse_grid(img.w, img.h),
            Kind::Hy => hy_grid(img.w, img.h)?,
            Kind::Gemma | Kind::Deep => unreachable!(),
        };
        let patches = match kind {
            Kind::Nemo => patches(img, gw, gh),
            Kind::Qwen => even_patches::<QWEN_PATCH>(img, gw, gh, false),
            Kind::Muse => even_patches::<MUSE_PATCH>(img, gw, gh, true),
            Kind::Hy => { let (w, h) = (gw * HY_CELL, gh * HY_CELL); let px = hy_resize(img, w, h); hy_patches(w, h, px) }
            Kind::Gemma | Kind::Deep => unreachable!(),
        };
        Ok(Picture { kind, id, gw, gh, fine: (gw * 2, gh * 2), patches: Mutex::new(patches), seen: OnceLock::new() })
    }
    pub fn take_patches(&self) -> Vec<f32> { std::mem::take(&mut *self.patches.lock().unwrap()) }
    /// Runs `f` on the patches without taking them out, so a failed read can be tried again.
    pub fn with_patches(&self, f: impl FnOnce(&[f32])) {
        let p = self.patches.lock().unwrap();
        f(&p);
    }
    pub fn set_seen(&self, v: Vec<f32>) { let _ = self.seen.set(v); }
    /// Tokens it takes: one per cell; for DeepSeek also its marks; for NemoChonk also one after every row but the last (the end mark that follows is ordinary text);
    /// for Hy4 one image_newline per row.
    pub fn tokens(&self) -> usize { match self.kind { Kind::Nemo => self.gw * self.gh + self.gh - 1, Kind::Deep => deep_tokens(self.gw, self.gh), Kind::Hy => (self.gw + 1) * self.gh, _ => self.gw * self.gh } }
    /// Stand-ins for its tokens in the text: no real tokens, and different ones for different pictures, so that comparing two
    /// texts also compares their pictures. Qwen4's also say how wide the picture is, because that decides about the positions of
    /// all tokens from there on (see `Places`): 10 bits after the first.
    pub fn ids(&self) -> impl Iterator<Item = u32> + '_ {
        (0..self.tokens() as u64).map(|i| {
            let x = (self.id ^ i.wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_mul(0xD6E8_FEB8_6659_FD93);
            1 << 31 | match self.kind { Kind::Nemo | Kind::Muse | Kind::Deep | Kind::Gemma | Kind::Hy => (x >> 33) as u32, Kind::Qwen => (self.gw as u32) << 21 | (x >> 43) as u32 }
        })
    }
    /// What the model gets instead of token embeddings, H values per token; after `Eyes::read`.
    pub fn seen(&self) -> Option<&[f32]> { self.seen.get().map(|v| &v[..]) }
}

/// Qwen4's positions, token by token. Text counts on by one. All tokens of a picture stand at the same time, and beside it at
/// their row and column; the text after it goes on behind its longer side.
#[derive(Clone, Copy, Default)]
pub struct Places { next: u32, seen: u32, wide: u32 }
impl Places {
    /// Time, and row << 16 | column.
    pub fn step(&mut self, id: u32) -> [u32; 2] {
        if id >> 31 == 0 { self.next = self.next() + 1; self.seen = 0; return [self.next - 1, 0]; }
        self.wide = (id >> 21 & 1023).max(1);
        let i = self.seen;
        self.seen += 1;
        [self.next, i / self.wide << 16 | i % self.wide]
    }
    /// The position of a text token that comes next.
    pub fn next(&self) -> u32 { if self.seen == 0 { self.next } else { self.next + self.wide.max(self.seen.div_ceil(self.wide)) } }
}

// ---------------------------------------------------------------- the picture reader
#[repr(C)] #[derive(Clone, Copy)] struct Norm { x: Ptr, w: Ptr, y: Ptr, n: i32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct Mul { w: Ptr, x: Ptr, add: Ptr, y: Ptr, t: i32, k: i32, n: i32, gelu: i32 }
#[repr(C)] #[derive(Clone, Copy)] pub struct MulQ8 { pub w: Ptr, pub s: Ptr, pub x: Ptr, pub add: Ptr, pub y: Ptr, pub t: i32, pub k: i32, pub n: i32, pub gelu: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct MulAdd { m: Mul, bias: Ptr } // these two as Muse's kernels want them (EYES_BIAS)
#[repr(C)] #[derive(Clone, Copy)] pub struct MulQ8Beside { pub m: MulQ8, pub bias: Ptr, pub ystride: i32, pub ycol: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Split { x: Ptr, rot: Ptr, y: Ptr, n: i32, np: i32, gw: i32, v: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Look { q: Ptr, k: Ptr, v: Ptr, s: Ptr, p: Ptr, z: Ptr, part: Ptr, o: Ptr, n: i32, np: i32, q0: i32, cnt: i32, parts: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Gated { a: Ptr, b: Ptr, y: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Fold { x: Ptr, y: Ptr, gw: i32 }

/// A layer's matrices, one after another in this order, then its two norms.
const PARTS: [(&str, usize, usize); 7] = [("attn_q", D, D), ("attn_k", D, D), ("attn_v", D, D), ("attn_out", D, D), ("ffn_gate", D, F), ("ffn_up", D, F), ("ffn_down", F, D)];
/// The most a layer and the tail take, in bf16: those of a file in Q8_0 are smaller.
const LAYER: usize = (4 * D * D + 3 * D * F) * 2 + 2 * D * 4;
const TAIL: usize = (4 * D * D + D * H + H * H) * 2 + 2 * D * 4; // merger and projector, input norm and merger norm

/// How a matrix of the reader lies in RAM and VRAM: in bf16 (from BF16 or F16), or from Q8_0 as it is: its whole numbers, a byte each,
/// row after row, then their scales as f16, [K / 32][rows]. `v_gemm_q8` multiplies with the file's weights themselves.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Form { Bf16, Q8 }
impl Form {
    fn of(t: &gguf::Tensor) -> Result<Form, String> { match t.ty { gguf::BF16 | gguf::F16 => Ok(Form::Bf16), gguf::Q8_0 => Ok(Form::Q8), ty => Err(format!("{}: type {ty} is not one the picture reader takes (BF16, F16, Q8_0)", t.name)) } }
    /// Bytes of a matrix of `k` columns and `r` rows.
    const fn bytes(self, k: usize, r: usize) -> usize { match self { Form::Bf16 => k * r * 2, Form::Q8 => k * r + k * r / 16 } }
}
/// Rows of `k` columns in Q8_0 blocks (an f16 scale, then 32 bytes) to where v_gemm_q8 wants them: the bytes row by row, then the scales by
/// blocks of 32 columns. They are the rows from `first` on of the `all` of the matrix at `to`, and several threads may each bring some.
pub unsafe fn unpack_q8(d: &[u8], k: usize, first: usize, all: usize, to: *mut u8) {
    let scales = to.add(k * all);
    for (row, blocks) in (first..all).zip(d.chunks_exact(k / 32 * 34)) {
        for (b, x) in blocks.chunks_exact(34).enumerate() {
            std::ptr::copy_nonoverlapping(x[2..].as_ptr(), to.add(row * k + b * 32), 32);
            std::ptr::copy_nonoverlapping(x.as_ptr(), scales.add((b * all + row) * 2), 2);
        }
    }
}

pub struct Eyes { w: Weights, first: Vec<f32>, stop: Vec<f32>, eps: f32, k: Kernels, forms: [Form; 7], ends: [Form; 2] }
unsafe impl Send for Eyes {}
#[derive(Clone, Copy)]
struct Kernels { norm: Kernel, gemm: Kernel, gemm_q8: Kernel, split: Kernel, dot: Kernel, soft: Kernel, val: Kernel, sum: Kernel, gate: Kernel, fold: Kernel }

/// f32 values that are bf16 ones written out: exact, or an error.
pub fn exact_bf16(v: &[f32], name: &str) -> Result<Vec<u16>, String> { v.iter().map(|x| if x.to_bits() & 0xFFFF == 0 { Ok((x.to_bits() >> 16) as u16) } else { Err(format!("{name} has more precision than expected")) }).collect() }

/// The same for a matrix as it lies in the file. F16 files are made from BF16 weights, whose 8 digits fit into F16's 11: turned back,
/// they are what they were. The picture readers calculate with BF16.
pub fn as_bf16<'a>(d: &'a [u8], ty: u32, name: &str) -> Result<std::borrow::Cow<'a, [u8]>, String> {
    if ty == gguf::BF16 { return Ok(d.into()); }
    let v: Vec<f32> = d.chunks_exact(2).map(|c| gguf::f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
    Ok(exact_bf16(&v, name)?.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>().into())
}
/// Whether the picture reader in this file can be used, from its list of tensors alone: said at the start, not at the first picture.
pub fn usable(file: &Path, kind: Kind, width: usize) -> Result<(), String> {
    let g = Gguf::open(file)?;
    if Kind::of(&g) != Some(kind) { return Err(format!("{} is not a picture reader for this model", file.display())); }
    if g.int("clip.vision.projection_dim").is_some_and(|x| x as usize != width) { return Err(format!("{} belongs to a model of another size", file.display())); }
    let quant: &[u32] = match kind { Kind::Muse => &[gguf::Q8_0, gguf::Q4_1], Kind::Nemo | Kind::Hy => &[gguf::Q8_0], _ => &[] };
    match g.tensors.values().find(|t| t.dims.len() > 1 && ![gguf::BF16, gguf::F16, gguf::F32].contains(&t.ty) && !quant.contains(&t.ty)) {
        Some(t) => Err(format!("{}: {} is quantized; pictures need the BF16 or the F16 file{}", file.display(), t.name, if quant.contains(&gguf::Q8_0) { ", or Q8_0" } else { "" })),
        None if kind == Kind::Muse => crate::muse::eyes::check(&g).map_err(|e| format!("{}: {e}", file.display())),
        None => Ok(()),
    }
}

pub fn floats_as(g: &Gguf, name: &str, len: usize) -> Result<Vec<f32>, String> {
    g.floats(name).and_then(|v| if v.len() == len { Ok(v) } else { Err(format!("{name}: unexpected size")) })
}
pub fn put_floats(to: &mut [u8], v: &[f32]) { for (o, x) in to.chunks_exact_mut(4).zip(v) { o.copy_from_slice(&x.to_le_bytes()); } }
/// The matrices of piece `i` (see `Fill`): name, columns, rows, and how they lie in memory.
fn matrices(i: usize, forms: [Form; 7], ends: [Form; 2]) -> Vec<(String, usize, usize, Form)> {
    if i < LAYERS { return PARTS.into_iter().zip(forms).map(|((n, k, r), f)| (format!("v.blk.{i}.{n}.weight"), k, r, f)).collect(); }
    vec![("mm.1.weight".into(), D, H, ends[0]), ("mm.2.weight".into(), H, H, ends[1])]
}
fn matrix<'a>(g: &'a Gguf, name: &str, k: usize, r: usize, form: Form) -> Result<&'a gguf::Tensor, String> {
    let t = g.tensor(name)?;
    if Form::of(t)? != form || t.dims.first() != Some(&k) || t.count() != k * r { return Err(format!("{name}: unexpected type or size")); }
    Ok(t)
}
/// `Fill` for this reader. The last piece is the merger, the projector and the norms of the input and of the merger.
fn fill(g: &Gguf, i: usize, forms: [Form; 7], ends: [Form; 2], to: &mut [u8], buf: &mut Aligned) -> Result<(), String> {
    let mut at = 0;
    if i == LAYERS {
        let name = "mm.patch_merger.weight";
        for (o, x) in to.chunks_exact_mut(2).zip(exact_bf16(&floats_as(g, name, 4 * D * D)?, name)?) { o.copy_from_slice(&x.to_le_bytes()); }
        at = 4 * D * D * 2;
    }
    for (name, k, r, form) in matrices(i, forms, ends) {
        let t = matrix(g, &name, k, r, form)?;
        let (d, to) = (g.read(t, 0, k * r, buf)?, &mut to[at..at + form.bytes(k, r)]);
        match form { Form::Q8 => unsafe { unpack_q8(d, k, 0, r, to.as_mut_ptr()) }, Form::Bf16 => to.copy_from_slice(&as_bf16(d, t.ty, &name)?) }
        at += form.bytes(k, r);
    }
    let norms = if i < LAYERS { [1, 2].map(|n| format!("v.blk.{i}.ln{n}.weight")) } else { ["v.pre_ln.weight".into(), "mm.input_norm.weight".into()] };
    for name in norms { put_floats(&mut to[at..at + D * 4], &floats_as(g, &name, D)?); at += D * 4; }
    Ok(())
}

impl Reader for Eyes {
    fn load(file: &Path, memory: EyesMemory) -> Result<Eyes, String> {
        let g = Gguf::open(file)?;
        let int = |k: &str| g.int(&format!("clip.vision.{k}")).unwrap_or(-1) as usize;
        if (int("block_count"), int("embedding_length"), int("feed_forward_length"), int("attention.head_count"), int("patch_size"), int("spatial_merge_size"), int("projection_dim"), int("preproc_image_size")) != (LAYERS, D, F, HEADS, PATCH, 2, H, LONGEST) || Kind::of(&g) != Some(Kind::Nemo) {
            return Err(format!("{} is not NemoChonk's picture reader", file.display()));
        }
        // every layer as the first: BF16 and F16 become bf16, Q8_0 stays as it is
        let mut forms = [Form::Bf16; 7];
        for (f, (n, _, _)) in forms.iter_mut().zip(PARTS) { *f = Form::of(g.tensor(&format!("v.blk.0.{n}.weight"))?)?; }
        let ends = [Form::of(g.tensor("mm.1.weight")?)?, Form::of(g.tensor("mm.2.weight")?)?];
        let layer = PARTS.iter().zip(forms).map(|(&(_, k, r), f)| f.bytes(k, r)).sum::<usize>() + 2 * D * 4;
        let tail = 4 * D * D * 2 + ends[0].bytes(D, H) + ends[1].bytes(H, H) + 2 * D * 4;
        for (name, k, r, form) in (0..=LAYERS).flat_map(|i| matrices(i, forms, ends)) { matrix(&g, &name, k, r, form)?; }
        let w = Weights::load(file, memory, [LAYERS, layer, tail], Box::new(move |g, i, to, buf| fill(g, i, forms, ends, to, buf)))?;
        // first matrix, turned: for each of the 588 values of a patch its 2048 weights
        let p = floats_as(&g, "v.patch_embd.weight", PX * D)?;
        let mut first = vec![0f32; PX * D];
        for o in 0..D { for k in 0..PX { first[k * D + o] = p[o * PX + k]; } }
        let module = Module::load(hip::gpu().nemochonk())?;
        let k = |n: &str| module.get(n);
        let k = Kernels { norm: k("v_norm"), gemm: k("v_gemm"), gemm_q8: k("v_gemm_q8"), split: k("v_split"), dot: k("v_dot"), soft: k("v_soft"), val: k("v_val"), sum: k("v_sum"), gate: k("v_gate"), fold: k("v_fold") };
        std::mem::forget(module);
        let eps = match g.meta.get("clip.vision.attention.layer_norm_epsilon") { Some(gguf::Value::Float(f)) => *f as f32, _ => 1e-5 };
        let stop = floats_as(&g, "v.token_embd.img_break", H)?;
        Ok(Eyes { w, first, stop, eps, k, forms, ends })
    }

    fn room(p: &Picture) -> usize { Self::lay(0, p.gw * p.gh * 4).1 as usize }
    fn read(&mut self, pic: &Picture, at: Ptr, main: Stream, copy: Stream, ferry: &Ferry) -> Result<(), String> {
        if pic.seen.get().is_some() { return Ok(()); }
        let (gw, gh) = (pic.gw * 2, pic.gh * 2);
        let n = gw * gh;
        let np = n.next_multiple_of(32);
        let k = self.k;
        let ([wa, wb, x, h, q, kk, v, ta, tb, s, p, z, part, rot], _) = Self::lay(at, n);
        // the first layer on the CPU, in strips of outputs that stay in its cache
        let mut e = vec![0f32; n * D];
        let first = &self.first;
        pic.with_patches(|px| each_chunk(&mut e, 64 * D, |c, out| {
            for strip in (0..D).step_by(128) {
                for (i, o) in out.chunks_mut(D).enumerate() {
                    let o = &mut o[strip..strip + 128];
                    for (j, &a) in px[(c * 64 + i) * PX..][..PX].iter().enumerate() { let w = &first[j * D + strip..][..128]; for (o, w) in o.iter_mut().zip(w) { *o += a * w; } }
                }
            }
        }));
        // cosine and sine for every place and frequency; rows turn the first half of a head, columns the second
        let mut r = vec![0f32; LONGEST / PATCH * HD];
        for pos in 0..LONGEST / PATCH { for i in 0..HD / 2 {
            let f = 10000f64.powf(-2.0 * (i % 32) as f64 / 64.0 - if i >= 32 { 2.0 / 128.0 } else { 0.0 });
            (r[pos * HD + i * 2], r[pos * HD + i * 2 + 1]) = ((pos as f64 * f).cos() as f32, (pos as f64 * f).sin() as f32);
        } }
        main.copy_h2d(x, e.as_ptr() as _, e.len() * 4);
        main.copy_h2d(rot, r.as_ptr() as _, r.len() * 4);
        self.w.send(LAYERS, wa, &main, &copy, ferry)?;
        copy.sync();
        main.zero(v, np * D * 4);
        main.sync();
        drop(e);
        let g = |n: usize, per: usize| n.div_ceil(per) as u32;
        let norm = |w: Ptr, y: Ptr| main.launch(k.norm, (n as u32, 1), 256, &Norm { x, w, y, n: D as i32, eps: self.eps });
        let mul = |t: usize, kk: usize, n: usize, (w, f): (Ptr, Form), a: Mul| match f {
            Form::Bf16 => main.launch(k.gemm, (g(t, 128), g(n, 128)), 256, &Mul { w, t: t as i32, k: kk as i32, n: n as i32, ..a }),
            Form::Q8 => main.launch(k.gemm_q8, (g(t, 128), g(n, 128)), 256, &MulQ8 { w, s: w + (kk * n) as Ptr, x: a.x, add: a.add, y: a.y, t: t as i32, k: kk as i32, n: n as i32, gelu: a.gelu }),
        };
        let m0 = Mul { w: 0, x: 0, add: 0, y: 0, t: 0, k: 0, n: 0, gelu: 0 };
        norm(wa + (self.w.tail - 2 * D * 4) as Ptr, x);
        main.sync();
        let ev = Events::<4>::new();
        for l in 0..LAYERS {
            // one layer's weights travel while the one before computes
            let (i, w) = (l % 2, [wa, wb][l % 2]);
            copy.wait_event(ev.0[2 + i]);
            self.w.send(l, w, &main, &copy, ferry)?;
            copy.record(ev.0[i]);
            main.wait_event(ev.0[i]);
            let mut at = w;
            let mat: [(Ptr, Form); 7] = std::array::from_fn(|i| { let ((_, a, b), f) = (PARTS[i], self.forms[i]); let p = at; at += f.bytes(a, b) as Ptr; (p, f) });
            norm(at, h);
            for (j, (m, y)) in [(mat[0], q), (mat[1], kk), (mat[2], v)].into_iter().enumerate() {
                mul(n, D, D, m, Mul { x: h, y: ta, ..m0 });
                main.launch(k.split, (n as u32, 1), 256, &Split { x: ta, rot, y, n: n as i32, np: np as i32, gw: gw as i32, v: (j == 2) as i32 });
            }
            for q0 in (0..n).step_by(QUERIES) {
                let cnt = QUERIES.min(n - q0);
                let a = Look { q, k: kk, v, s, p, z, part, o: h, n: n as i32, np: np as i32, q0: q0 as i32, cnt: cnt as i32, parts: np.div_ceil(PART) as i32 };
                main.launch(k.dot, ((HEADS * QUERIES / 128) as u32, g(n, 128)), 256, &a);
                main.launch(k.soft, (cnt as u32, HEADS as u32), 256, &a);
                main.launch(k.val, ((HEADS * QUERIES / 128) as u32, a.parts as u32), 256, &a);
                main.launch(k.sum, (cnt as u32, HEADS as u32), 128, &a);
            }
            mul(n, D, D, mat[3], Mul { x: h, add: x, ..m0 });
            norm(at + (D * 4) as Ptr, h);
            for o in (0..n).step_by(MLP) {
                let (c, from) = (MLP.min(n - o), h + (o * D * 4) as Ptr);
                mul(c, D, F, mat[4], Mul { x: from, y: ta, ..m0 });
                mul(c, D, F, mat[5], Mul { x: from, y: tb, ..m0 });
                main.launch(k.gate, (g(c * F, 256), 1), 256, &Gated { a: ta, b: tb, y: s });
                mul(c, F, D, mat[6], Mul { x: s, add: x + (o * D * 4) as Ptr, ..m0 });
            }
            main.record(ev.0[2 + i]);
        }
        // four patches become one, then the model's own width
        main.sync();
        copy.sync();
        self.w.send(LAYERS, wa, &main, &copy, ferry)?;
        copy.sync();
        let cells = n / 4;
        norm(wa + (self.w.tail - D * 4) as Ptr, h);
        main.launch(k.fold, (cells as u32, 1), 256, &Fold { x: h, y: q, gw: gw as i32 });
        let one = wa + (4 * D * D * 2) as Ptr;
        mul(cells, 4 * D, D, (wa, Form::Bf16), Mul { x: q, y: h, ..m0 });
        mul(cells, D, H, (one, self.ends[0]), Mul { x: h, y: q, gelu: 1, ..m0 });
        mul(cells, H, H, (one + self.ends[0].bytes(D, H) as Ptr, self.ends[1]), Mul { x: q, y: x, ..m0 });
        let mut c = vec![0f32; cells * H];
        main.sync();
        main.copy_d2h(c.as_mut_ptr() as _, x, c.len() * 4);
        main.sync();
        let mut out = Vec::with_capacity(pic.tokens() * H);
        for (i, row) in c.chunks(pic.gw * H).enumerate() { if i > 0 { out.extend(&self.stop); } out.extend(row); }
        pic.set_seen(out);
        drop(pic.take_patches());
        Ok(())
    }
}
impl Eyes {
    /// Hands out the working memory for `n` patches from `at` on; returns it and where it ends.
    fn lay(at: Ptr, n: usize) -> ([Ptr; 14], Ptr) {
        let np = n.next_multiple_of(32);
        let mlp = n.min(MLP) * F * 4;
        let mut at = at;
        let sizes = [LAYER.max(TAIL), LAYER.max(TAIL), n * D * 4, n * D * 4, n * D * 4, n * D * 4, np * D * 4, (n * D * 4).max(mlp), mlp, HEADS * QUERIES * np * 4, HEADS * QUERIES * np * 4, HEADS * QUERIES * 4, HEADS * QUERIES * np.div_ceil(PART) * HD * 4, LONGEST / PATCH * HD * 4];
        let p = sizes.map(|n| { let p = at; at += n.next_multiple_of(4096) as Ptr; p });
        (p, at)
    }
}

/// `pyroclast eyes-test`: NemoChonk's products with weights from a Q8_0 file (v_gemm_q8, after `unpack_q8`) against the same in f64,
/// on made-up numbers; beside them v_gemm with those weights rounded to bf16, which is what the file's weights would lose that way.
/// Then the same for Muse's, whose products also add something and lie side by side.
pub fn eyes_test() -> Result<(), String> {
    let (nemo, muse) = (Module::load(hip::gpu().nemochonk()), Module::load(hip::gpu().muse()));
    if let (Err(e), Err(_)) = (&nemo, &muse) { return Err(e.clone()); }
    for (name, m) in [("NemoChonk", nemo), ("Muse Glimmer", muse)] {
        match m { Ok(m) => { println!("{name}"); eyes_test_of(&m, name != "NemoChonk")? } Err(e) => println!("{name}: left out, {e}") }
    }
    println!("eyes-test: PASS");
    Ok(())
}
fn eyes_test_of(module: &Module, beside: bool) -> Result<(), String> {
    let (q8, bf) = (module.get("v_gemm_q8"), module.get("v_gemm"));
    let s = Stream::new();
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut rnd = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed >> 40) as f32 / 8388608.0 - 1.0 };
    let up = |v: *const u8, n: usize| { let p = hip::malloc(n); s.copy_h2d(p, v, n); s.sync(); p };
    let mut bad = vec![];
    for (t, k, n) in [(300usize, 2048usize, 1000usize), (77, 6144, 2048), (130, 2048, 3072)] {
        let x: Vec<f32> = (0..t * k).map(|_| rnd() * 3.0).collect();
        // the file's blocks: a scale, then 32 whole numbers; the scales differ a lot, as in real matrices
        let mut file = vec![0u8; n * k / 32 * 34];
        for b in file.chunks_exact_mut(34) {
            let d = gguf::f32_to_f16((rnd() + 1.1) * 0.004);
            b[..2].copy_from_slice(&d.to_le_bytes());
            for q in &mut b[2..] { *q = ((rnd() * 127.4).round() as i32).clamp(-127, 127) as i8 as u8; }
        }
        let weight = |r: usize, c: usize| { let b = &file[(r * k / 32 + c / 32) * 34..]; gguf::f16_to_f32(u16::from_le_bytes([b[0], b[1]])) * b[2 + c % 32] as i8 as f32 };
        let mut packed = vec![0u8; Form::Q8.bytes(k, n)];
        unsafe { unpack_q8(&file, k, 0, n, packed.as_mut_ptr()) };
        let rounded: Vec<u16> = (0..n * k).map(|i| { let v = weight(i / k, i % k).to_bits(); ((v + 0x7FFF + (v >> 16 & 1)) >> 16) as u16 }).collect();
        let (dx, dq, db) = (up(x.as_ptr() as _, x.len() * 4), up(packed.as_ptr(), packed.len()), up(rounded.as_ptr() as _, rounded.len() * 2));
        // Muse: a row of results has room for three matrices, and this one is the second
        let (wide, col) = if beside { (3 * n, n) } else { (n, 0) };
        let add: Vec<f32> = (0..n).map(|_| if beside { rnd() * 50.0 } else { 0.0 }).collect();
        let (da, dy) = (up(add.as_ptr() as _, n * 4), hip::malloc(t * wide * 4));
        let g = (t.div_ceil(128) as u32, n.div_ceil(128) as u32);
        let run = |f: &dyn Fn(), wide: usize| { s.zero(dy, t * wide * 4); f(); s.sync(); let mut y = vec![0f32; t * wide]; s.copy_d2h(y.as_mut_ptr() as _, dy, y.len() * 4); s.sync(); y };
        let (t_, k_, n_) = (t as i32, k as i32, n as i32);
        let all = run(&|| {
            let m = MulQ8 { w: dq, s: dq + (k * n) as Ptr, x: dx, add: 0, y: dy, t: t_, k: k_, n: n_, gelu: 0 };
            if beside { s.launch(q8, g, 256, &MulQ8Beside { m, bias: da, ystride: wide as i32, ycol: col as i32 }) } else { s.launch(q8, g, 256, &m) }
        }, wide);
        if all.iter().enumerate().any(|(i, &v)| !(col..col + n).contains(&(i % wide)) && v != 0.0) { bad.push(format!("{t} x {k} x {n} writes beside its place")); }
        let yq: Vec<f32> = all.chunks(wide).flat_map(|row| &row[col..col + n]).copied().collect();
        let yb = run(&|| { let m = Mul { w: db, x: dx, add: 0, y: dy, t: t_, k: k_, n: n_, gelu: 0 }; if beside { s.launch(bf, g, 256, &MulAdd { m, bias: da }) } else { s.launch(bf, g, 256, &m) } }, n);
        let product = |w: &dyn Fn(usize) -> f64| {
            let w64: Vec<f64> = (0..n * k).map(w).collect();
            let mut want = vec![0f64; t * n];
            std::thread::scope(|sc| for (i, row) in want.chunks_mut(n).enumerate() {
                let (x, w64, add) = (&x[i * k..][..k], &w64, &add);
                sc.spawn(move || for (r, o) in row.iter_mut().enumerate() { *o = x.iter().zip(&w64[r * k..][..k]).map(|(&a, &b)| a as f64 * b).sum::<f64>() + add[r] as f64; });
            });
            want
        };
        let (want, near) = (product(&|i| weight(i / k, i % k) as f64), product(&|i| f32::from_bits((rounded[i] as u32) << 16) as f64));
        let rms = (want.iter().map(|v| v * v).sum::<f64>() / want.len() as f64).sqrt();
        let off = |y: &[f32], want: &[f64]| y.iter().zip(want).map(|(&a, &b)| (a as f64 - b).abs()).fold(0f64, f64::max) / rms;
        let (eq, eb, own) = (off(&yq, &want), off(&yb, &want), off(&yb, &near));
        // what the inputs lose, split into two bf16 numbers, is the same for both kernels
        println!("{t} patches x {k} x {n} rows, off by at most (of the mean size of a result): Q8_0 as it is {eq:.2e} | weights rounded to bf16 {eb:.2e}, from their own product {own:.2e}");
        if !(eq < 2.0 * own && eq * 50.0 < eb) { bad.push(format!("{t} x {k} x {n}")); }
        for p in [dx, dq, db, da, dy] { hip::free(p); }
    }
    if bad.is_empty() { Ok(()) } else { Err(format!("eyes-test: FAIL ({})", bad.join(", "))) }
}

/// `pyroclast see FILE`: the picture reader alone, without the language model.
pub fn see(reader: &Path, file: &str, out: Option<&str>, card: Option<usize>, memory: EyesMemory) -> Result<(), String> {
    let g = Gguf::open(reader)?;
    match Kind::of(&g) {
        Some(Kind::Nemo) => see_with::<Eyes>(Kind::Nemo, reader, file, out, card, memory),
        Some(Kind::Qwen) if g.int("clip.vision.projection_dim") == Some(crate::flash::model::H as _) => see_with::<crate::flash::eyes::Eyes>(Kind::Qwen, reader, file, out, card, memory),
        Some(Kind::Qwen) => see_with::<crate::qwen4::eyes::Eyes>(Kind::Qwen, reader, file, out, card, memory),
        Some(Kind::Muse) => see_with::<crate::muse::eyes::Eyes>(Kind::Muse, reader, file, out, card, memory),
        Some(Kind::Deep) => see_with::<crate::deepseek::eyes::Eyes>(Kind::Deep, reader, file, out, card, memory),
        Some(Kind::Gemma) => see_with::<crate::gemma::eyes::Eyes>(Kind::Gemma, reader, file, out, card, memory),
        Some(Kind::Hy) => see_with::<crate::hy4::eyes::Eyes>(Kind::Hy, reader, file, out, card, memory),
        None => Err(format!("{} is not a picture reader for these models", reader.display())),
    }
}
/// Whether `need` more bytes fit on the card beside `used` GiB, with some left for Windows.
fn fits(need: usize, used: f64, total: usize) -> bool { let g = (1u64 << 30) as f64; used + need as f64 / g <= total as f64 / g - 0.6 }
fn see_with<E: Reader>(kind: Kind, reader: &Path, file: &str, out: Option<&str>, card: Option<usize>, memory: EyesMemory) -> Result<(), String> {
    let t = std::time::Instant::now();
    let img = open(&std::fs::read(file).map_err(|e| format!("{file}: {e}"))?)?;
    let p = Picture::new(kind, 0, &img)?;
    println!("{} x {} pixels -> {} x {} cells, {} tokens, prepared in {:.0} ms", img.w, img.h, p.gw, p.gh, p.tokens(), t.elapsed().as_secs_f64() * 1e3);
    if let Some(o) = out { save(&format!("{o}.patches"), &p.patches.lock().unwrap())?; }
    hip::init(card)?;
    let (t, need, (free, total)) = (std::time::Instant::now(), E::room(&p), hip::mem_info());
    let g = (1u64 << 30) as f64;
    // a server may be running beside this: leave Windows some VRAM, or it starts moving things to RAM
    let used = crate::win::of_card(&crate::win::vram_in_use(), hip::gpu().luid, &hip::gpu().pci).unwrap_or(0.0);
    println!("needs {:.2} GiB of VRAM for now; in use by all programs {used:.2}, free {:.2}", need as f64 / g, free as f64 / g);
    if !fits(need, used, total) { return Err("not enough free VRAM for this picture now".into()); }
    let mut e = E::load(reader, memory)?;
    println!("reader loaded in {:.2} s", t.elapsed().as_secs_f64());
    let (at, main, copy) = (hip::try_malloc(need)?, Stream::new(), Stream::new());
    for _ in 0..2 { // the second time without warm-up
        let q = Picture::new(kind, 0, &img)?;
        let t = std::time::Instant::now();
        e.read(&q, at, main, copy, &Ferry::new())?;
        println!("read in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
        if let Some(o) = out { save(&format!("{o}.seen"), q.seen().unwrap())?; }
    }
    Ok(())
}
fn save(f: &str, v: &[f32]) -> Result<(), String> { std::fs::write(f, unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }).map_err(|e| format!("{f}: {e}")) }

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn gemma_sizes() {
        for (w, h, most, want) in [(960, 672, 280, (20, 14)), (100, 100, 280, (16, 16)), (1920, 1080, 280, (22, 12)), (1920, 1080, 1120, (44, 25)), (10000, 1, 280, (280, 1)), (1, 10000, 70, (1, 70))] {
            assert_eq!(gemma_grid(w, h, most), want, "{w} x {h}");
        }
    }
    #[test] fn sizes() {
        // (picture, cells) as in the reference: at most 1540 on the longer side, then up to whole cells
        for ((w, h), want) in [((1540, 1540), (55, 55)), ((28, 28), (1, 1)), ((1, 1), (1, 1)), ((29, 28), (2, 1)), ((4000, 3000), (55, 42)), ((3000, 4000), (42, 55)), ((1920, 1080), (55, 31)), ((10000, 10), (55, 1)), ((640, 480), (23, 18))] { assert_eq!(grid(w, h), want, "{w} x {h}"); }
    }
    #[test] fn deep_sizes() {
        // patches, as DeepSeek's own preparation has them
        for ((w, h), want) in [((640, 480), (46, 35)), ((1920, 1080), (122, 69)), ((256, 256), (39, 39)), ((100, 50), (55, 28)), ((4000, 3000), (108, 81)), ((48, 80), (31, 51)), ((3000, 40), (337, 5)), ((30, 4000), (4, 449)), ((544, 544), (39, 39)), ((1, 1), (39, 39)), ((20000, 21), (1429, 2))] { assert_eq!(deep_grid(w, h), want, "{w} x {h}"); }
        for w in (1..3000).step_by(7) { for h in (1..9000).step_by(61) { let (a, b) = deep_grid(w, h); assert!(a > 0 && b > 0 && deep_tokens(a.div_ceil(DEEP_FOLD), b.div_ceil(DEEP_FOLD)) <= DEEP_TOKENS, "{w} x {h}"); } }
    }
    #[test] fn qwen_sizes() {
        // as the model's own preparation has them
        for ((w, h), want) in [((640, 480), (20, 15)), ((1920, 1080), (60, 34)), ((256, 256), (8, 8)), ((10, 10), (8, 8)), ((100, 50), (12, 6)), ((4000, 3000), (73, 55)), ((48, 80), (7, 11))] { assert_eq!(qwen_grid(w, h).unwrap(), want, "{w} x {h}"); }
        assert!(qwen_grid(2010, 10).is_err());
    }
    #[test] fn muse_sizes() {
        // as the model's own preparation has them
        for ((w, h), want) in [((640, 480), (23, 17)), ((1920, 1080), (69, 39)), ((28, 28), (1, 1)), ((10, 10), (1, 1)), ((4000, 3000), (73, 55)), ((3000, 4000), (55, 73)), ((224, 224), (8, 8)), ((3840, 2160), (85, 48)), ((5000, 40), (178, 1)), ((17, 900), (1, 33)), ((986, 1262), (36, 46)), ((442, 2974), (16, 107)), ((1642, 1981), (58, 70)), ((654, 389), (24, 14)), ((292, 101), (11, 4)), ((1664, 2270), (54, 74)), ((3779, 1205), (113, 36)), ((3298, 3154), (65, 62)), ((261, 929), (9, 33)), ((2151, 2218), (63, 65)), ((1495, 1153), (53, 41)), ((3213, 727), (115, 26)), ((3406, 454), (121, 16)), ((1092, 898), (39, 32)), ((3882, 3818), (64, 63)), ((125, 3415), (5, 122)), ((2644, 3324), (57, 71)), ((1086, 3298), (36, 111)), ((1133, 812), (40, 29)), ((695, 1289), (25, 46))] { assert_eq!(muse_grid(w, h), want, "{w} x {h}"); }
    }
    #[test] fn qwen_places() {
        // two words, a picture 3 wide and 2 high, a word, one 2 wide and 4 high, a word
        let pic = |w: u32, n: u32| (0..n).map(move |i| 1 << 31 | w << 21 | i * 7);
        let ids: Vec<u32> = [5, 6].into_iter().chain(pic(3, 6)).chain([9]).chain(pic(2, 8)).chain([8]).collect();
        let mut p = Places::default();
        let v: Vec<[u32; 3]> = ids.iter().map(|&i| { let [t, y] = p.step(i); [t, t + (y >> 16), t + (y & 0xFFFF)] }).collect();
        assert_eq!(v[..9], [[0, 0, 0], [1, 1, 1], [2, 2, 2], [2, 2, 3], [2, 2, 4], [2, 3, 2], [2, 3, 3], [2, 3, 4], [5, 5, 5]]);
        assert_eq!((v[9], v[16], v[17], p.next()), ([6, 6, 6], [6, 9, 7], [10, 10, 10], 11));
        let img = Rgb { w: 90, h: 300, px: vec![9; 90 * 300 * 3] };
        let a = Picture::new(Kind::Qwen, 1, &img).unwrap();
        assert!(a.tokens() == a.gw * a.gh && a.ids().all(|i| i >> 31 == 1 && (i >> 21 & 1023) as usize == a.gw));
    }
    #[test] fn resizing() {
        let img = Rgb { w: 97, h: 61, px: vec![200; 97 * 61 * 3] };
        assert!(resize(&img, 64, 96, false).iter().chain(&resize(&img, 64, 96, true)).all(|&p| p == 200));
        let ramp = Rgb { w: 64, h: 2, px: (0..128).flat_map(|i| [(i % 64 * 4) as u8; 3]).collect() };
        let r = resize(&ramp, 32, 2, false);
        assert!((4..28).all(|i| (r[i * 3] as i32 - (i as i32 * 8 + 2)).abs() <= 1), "{:?}", &r[..96]);
    }
    #[test] fn base64_text() {
        assert_eq!(base64("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(base64("aGVs\nbG8h").unwrap(), b"hello!");
        assert!(base64("a*b").is_err());
    }
    #[test] fn eyes_memory_fallback() {
        let need = 3usize << 30;
        assert!(EyesMemory::Auto.in_ram_with(need, Some(need + RAM_SPARE)));
        assert!(!EyesMemory::Auto.in_ram_with(need, Some(need + RAM_SPARE - 1)));
        assert!(EyesMemory::Auto.in_ram_with(need, None));
        assert!(!EyesMemory::File.in_ram_with(need, Some(usize::MAX)));
        assert!(EyesMemory::Ram.in_ram_with(need, Some(0)));
        assert_eq!(EyesMemory::parse("auto").unwrap(), EyesMemory::Auto);
        assert_eq!(EyesMemory::parse("ram").unwrap(), EyesMemory::Ram);
        assert_eq!(EyesMemory::parse("file").unwrap(), EyesMemory::File);
        assert!(EyesMemory::parse("ssd").is_err());
    }
    #[test] fn opens_a_bitmap() {
        // 2 x 1 pixels, 24 bit: red, blue
        let mut b = b"BM".to_vec();
        for v in [62u32, 0, 54, 40, 2, 1, 1 | 24 << 16, 0, 8, 0, 0, 0, 0] { b.extend(v.to_le_bytes()); }
        b.extend([0, 0, 255, 255, 0, 0, 0, 0]);
        let p = open(&b).unwrap();
        assert_eq!((p.w, p.h, &p.px[..]), (2, 1, &[255, 0, 0, 0, 0, 255][..]));
        assert!(open(b"no picture").is_err() && open(&[]).is_err());
    }
    #[test] fn hy_sizes_and_resize() {
        // Dynamic Hy4 size: align 32, min 4096 pixels, max 4194304 pixels, round half to even.
        for ((w, h), want) in [((640, 480), (20, 15)), ((1920, 1080), (60, 34)), ((100, 100), (3, 3)), ((10, 10), (2, 2)), ((2048, 2048), (64, 64)), ((32, 32), (2, 2)), ((4000, 100), (125, 3))] {
            assert_eq!(hy_grid(w, h).unwrap(), want, "{w} x {h}");
        }
        // A 64x64 picture has six media slots for its 2x2 cell grid.
        let img = Rgb { w: 64, h: 64, px: vec![128; 64 * 64 * 3] };
        let p = Picture::new(Kind::Hy, 1, &img).unwrap();
        assert_eq!((p.gw, p.gh, p.fine, p.tokens()), (2, 2, (4, 4), 6));
        assert_eq!(p.take_patches().len(), 4 * 4 * 3 * 16 * 16);
        // A flat picture stays flat through the bicubic resize, and every 16x16 patch is normalized to [-1, 1].
        let img = Rgb { w: 100, h: 80, px: vec![255; 100 * 80 * 3] };
        let px = hy_resize(&img, 96, 64);
        assert!(px.iter().all(|&x| x == 255));
        let q = Picture::new(Kind::Hy, 1, &img).unwrap();
        assert_eq!((q.gw, q.gh, q.tokens()), (3, 2, 8));
        assert!(q.take_patches().iter().all(|&x| x == 1.0));
    }
    // mtmd-image.cpp always runs the horizontal pass before the vertical one, as here. Pillow can swap that order
    // when both edges shrink, which changes a few pixels by 1 LSB (100x80 below); the model's mtmd path is the reference.
    #[test] fn hy_preprocessing_matches_mtmd() {
        let make = |w, h| {
            let mut px = Vec::with_capacity(w * h * 3);
            for y in 0..h { for x in 0..w { px.extend([(x * 3 + y * 5) as u8, (x * 7 + y * 11) as u8, (x * x + y * 13) as u8]); } }
            Rgb { w, h, px }
        };
        let fnv = |b: &[u8]| -> u64 { b.iter().fold(14695981039346656037u64, |h, &v| (h ^ v as u64).wrapping_mul(1099511628211)) };
        for ((w, h), (gw, gh), want) in [
            ((333, 211), (10, 7), 3857036101841538609u64),
            ((100, 80), (3, 2), 6783214365573468790),
            ((257, 319), (8, 10), 6065990870703538049),
        ] {
            assert_eq!(hy_grid(w, h).unwrap(), (gw, gh), "grid {w} x {h}");
            let out = hy_resize(&make(w, h), gw * HY_CELL, gh * HY_CELL);
            assert_eq!(out.len(), gw * gh * HY_CELL * HY_CELL * 3);
            assert_eq!(fnv(&out), want, "Pillow bicubic differs for {w} x {h}");
        }
        let img = make(100, 80);
        let out = hy_resize(&img, 96, 64);
        assert_eq!(&out[..9], &[1, 2, 2, 4, 9, 3, 7, 17, 6]);
        let q = Picture::new(Kind::Hy, 1, &img).unwrap();
        let patches = q.take_patches();
        assert!((patches[0] + 0.99215686).abs() < 1e-6 && (patches[1] + 0.96862745).abs() < 1e-6);
    }
    #[test] fn stand_ins() {
        let img = Rgb { w: 60, h: 60, px: vec![9; 60 * 60 * 3] };
        let (a, b) = (Picture::new(Kind::Nemo, 1, &img).unwrap(), Picture::new(Kind::Nemo, 2, &img).unwrap());
        assert_eq!(a.tokens(), 3 * 3 + 2);
        assert!(a.ids().all(|i| i >> 31 == 1) && a.ids().zip(b.ids()).filter(|x| x.0 == x.1).count() == 0);
        // an even picture stays even
        let p = a.patches.lock().unwrap();
        assert!(p.iter().enumerate().all(|(i, x)| { let c = i % PX / 196; (x - (9.0 / 255.0 - MEAN[c]) / STD[c]).abs() < 1e-5 }));
    }
}
