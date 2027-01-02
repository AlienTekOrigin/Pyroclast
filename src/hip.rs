#![allow(dead_code)]
// The slice of the HIP runtime Pyroclast uses, loaded at run time (amdhip64_7.dll on Windows, libamdhip64.so on Linux; nothing is linked).
use std::cell::Cell;
use std::ffi::{c_char, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::ptr::null_mut;
use std::sync::OnceLock;

pub type Ptr = u64; // a device address (HIP on one GPU: plain 64-bit pointers, host-pinned memory included)
type H = *mut c_void;

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryExW(name: *const u16, file: H, flags: u32) -> H;
    fn GetProcAddress(m: H, name: *const c_char) -> H;
    fn GetLastError() -> u32;
}
#[cfg(not(windows))]
extern "C" {
    fn dlopen(filename: *const c_char, flags: i32) -> H;
    fn dlsym(handle: H, symbol: *const c_char) -> H;
    fn dlerror() -> *const c_char;
}
const RTLD_NOW: i32 = 2;

macro_rules! hip_api {
    ($($name:ident : fn($($t:ty),*);)*) => {
        #[allow(non_snake_case)]
        struct Api { $($name: unsafe extern "C" fn($($t),*) -> i32,)* hipGetErrorString: unsafe extern "C" fn(i32) -> *const c_char }
        impl Api {
            unsafe fn load(m: H) -> Result<Api, String> {
                Ok(Api {
                    $($name: std::mem::transmute::<H, unsafe extern "C" fn($($t),*) -> i32>(sym(m, stringify!($name))?),)*
                    hipGetErrorString: std::mem::transmute::<H, unsafe extern "C" fn(i32) -> *const c_char>(sym(m, "hipGetErrorString")?),
                })
            }
        }
    };
}

hip_api! {
    hipInit: fn(u32);
    hipSetDevice: fn(i32);
    hipGetDeviceCount: fn(*mut i32);
    hipGetDevicePropertiesR0600: fn(*mut c_void, i32);
    hipDeviceGetPCIBusId: fn(*mut c_char, i32, i32);
    hipMemGetInfo: fn(*mut usize, *mut usize);
    hipMalloc: fn(*mut H, usize);
    hipFree: fn(H);
    hipHostMalloc: fn(*mut H, usize, u32);
    hipHostFree: fn(H);
    hipHostRegister: fn(H, usize, u32);
    hipHostUnregister: fn(H);
    hipHostGetDevicePointer: fn(*mut H, H, u32);
    hipStreamCreateWithFlags: fn(*mut H, u32);
    hipStreamSynchronize: fn(H);
    hipStreamWaitEvent: fn(H, H, u32);
    hipEventCreateWithFlags: fn(*mut H, u32);
    hipEventDestroy: fn(H);
    hipEventRecord: fn(H, H);
    hipEventQuery: fn(H);
    hipEventSynchronize: fn(H);
    hipMemcpyAsync: fn(H, H, usize, i32, H);
    hipMemsetAsync: fn(H, i32, usize, H);
    hipModuleLoadData: fn(*mut H, *const c_void);
    hipModuleGetFunction: fn(*mut H, H, *const c_char);
    hipModuleLaunchKernel: fn(H, u32, u32, u32, u32, u32, u32, u32, H, *mut *mut c_void, *mut *mut c_void);
}

unsafe fn sym(m: H, name: &str) -> Result<H, String> {
    let c = CString::new(name).unwrap();
    #[cfg(windows)] { let p = GetProcAddress(m, c.as_ptr()); if p.is_null() { return Err(format!("amdhip64_7.dll has no {name}")); } return Ok(p); }
    #[cfg(not(windows))] { let p = dlsym(m, c.as_ptr()); if p.is_null() { return Err(format!("libamdhip64.so has no {name}")); } return Ok(p); }
}

static API: OnceLock<Api> = OnceLock::new();
fn api() -> &'static Api { API.get().expect("hip::init was not called") }

#[track_caller]
fn ck(r: i32, what: &str) {
    if r != 0 {
        let s = unsafe { CStr::from_ptr((api().hipGetErrorString)(r)) }.to_string_lossy();
        // at a start with much page-locked RAM that is the first suspect, and the next start will lock less
        if let Some((had, most)) = if r == 719 { crate::pins::gave_up() } else { None } { panic!("HIP {what} failed: {s} ({r})\n{}{}", less(had, most), several()); }
        let several = if r == 719 { several() } else { String::new() };
        let hint = if r == 719 && crate::mem::MUCH.load(std::sync::atomic::Ordering::Relaxed) { "\nIf this happens at every start: some PCs do not cope with so much page-locked RAM. Set the environment variable PYROCLAST_LOCK to the most GiB to\nlock, for example 16, or 0. That is slower, but the answers are as good." } else { "" };
        panic!("HIP {what} failed: {s} ({r}){several}{hint}");
    }
}
fn try_ck(r: i32, what: &str) -> Result<(), String> {
    if r == 0 { return Ok(()); }
    let s = unsafe { CStr::from_ptr((api().hipGetErrorString)(r)) }.to_string_lossy().into_owned();
    let more = if r == 719 { crate::pins::gave_up() } else { None }.map_or(String::new(), |(had, most)| format!("\n{}{}", less(had, most), several()));
    Err(format!("HIP {what}: {s} ({r}){more}"))
}
/// Another suspect if the driver gives up: more than one graphics unit, the card and the one inside the processor.
fn several() -> String {
    match GPU.get() { Some(g) if g.siblings > 1 && std::env::var_os("HIP_VISIBLE_DEVICES").is_none() => format!("\nThis PC has {} AMD graphics units. On one such PC this went away once HIP saw only the card: set the environment variable HIP_VISIBLE_DEVICES to {}.", g.siblings, g.index), _ => String::new() }
}
/// `most`: None if there is nothing left that could stay unlocked.
fn less(had: f64, most: Option<f64>) -> String {
    match most {
        Some(most) => format!("The graphics driver gave up with {had:.1} GiB of RAM page-locked, which is too much on some PCs. Pyroclast has noted that and will lock at most {most:.1} GiB\non this PC: {}. Reading gets a little slower that way, the answers are as good.", crate::pins::AGAIN),
        None => format!("The graphics driver gave up with {had:.1} GiB of RAM page-locked. The graphics card reads all of that by itself, so Pyroclast cannot lock less: starting again will hardly help.\nWith a Qwen4 model the option --table disk does, because its word table then stays on the SSD. Otherwise a smaller model file is needed."),
    }
}
/// For tests: as if HIP had returned this error.
pub fn pretend(r: i32) { ck(r, "nothing, for a test") }

/// ROCm only says that it finds no card. On Linux the reason is mostly one of the two files through which it talks to the card.
#[cfg(windows)] fn no_card() -> String { String::new() }
#[cfg(not(windows))]
fn no_card() -> String {
    let boxed = ["/.dockerenv", "/run/.containerenv"].iter().any(|p| Path::new(p).exists());
    let cards: Vec<PathBuf> = std::fs::read_dir("/dev/dri").into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("renderD"))).collect();
    // for each of them whether it may be used, may not, or is missing. /dev/kfd answers with EINVAL if there is no card behind it
    use std::io::ErrorKind::{NotFound, PermissionDenied};
    let ask = |p: &Path| match std::fs::OpenOptions::new().read(true).write(true).open(p) { Err(e) if e.kind() == NotFound => None, Err(e) if e.kind() == PermissionDenied => Some(false), _ => Some(true) };
    let (file, there) = match ask(Path::new("/dev/kfd")) {
        Some(true) if cards.iter().any(|c| ask(c) == Some(true)) => return String::new(),
        Some(true) => cards.first().map_or(("/dev/dri/renderD*".into(), false), |c| (c.display().to_string(), true)),
        x => ("/dev/kfd".to_string(), x.is_some()),
    };
    let group = std::fs::metadata(&file).map_or(0, |m| std::os::unix::fs::MetadataExt::gid(&m));
    match (there, boxed) {
        (true, true) => format!("\n{file} belongs to the group {group}, and the container is not in it. On the PC, tools/docker_env.sh writes the right groups to .env, or set RENDER_GID={group} there."),
        (true, false) => format!("\nYour user may not use {file}. Usually this helps, followed by a new login: sudo usermod -aG render,video $USER"),
        (false, true) => format!("\n{file} is not in the container. It has to be started with --device /dev/kfd --device /dev/dri, as compose.yaml does."),
        (false, false) => format!("\n{file} is missing: the amdgpu driver does not run, or without its part for calculations. A newer kernel usually has it."),
    }
}

/// Finds the ROCm folder: PYROCLAST_ROCM, or `rocm-10.2` (Windows) / `rocm` (Linux) beside any parent folder of the program; on Linux then
/// /opt/rocm and what HIP_PATH or ROCM_PATH name. Not so on Windows: these often name an older ROCm, and the driver brings a library that fits.
pub fn rocm_dir() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("PYROCLAST_ROCM") { return Some(p.into()); }
    let exe = std::env::current_exe().ok()?;
    #[cfg(windows)] { exe.ancestors().map(|a| a.join("rocm-10.2")).find(|p| p.join("bin").join("amdhip64_7.dll").exists()) }
    #[cfg(not(windows))] {
        exe.ancestors().map(|a| a.join("rocm")).find(|p| hip_library_in(p).is_some())
            .or_else(|| std::iter::once(PathBuf::from("/opt/rocm")).chain(["HIP_PATH", "ROCM_PATH"].iter().filter_map(std::env::var_os).map(PathBuf::from)).find(|p| hip_library_in(p).is_some()))
    }
}

/// The HIP runtime shared library inside a Linux ROCm folder (lib/libamdhip64.so.7, lib/libamdhip64.so, ...).
#[cfg(not(windows))]
fn hip_library_in(dir: &Path) -> Option<PathBuf> {
    let names = ["lib/libamdhip64.so.7", "lib/libamdhip64.so", "bin/libamdhip64.so.7", "bin/libamdhip64.so"];
    names.iter().map(|n| dir.join(n)).find(|p| p.exists())
        .or_else(|| std::fs::read_dir(dir.join("lib")).ok()?.flatten().map(|e| e.path()).find(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("libamdhip64.so"))))
}

/// (chip, NemoChonk's kernels, Qwen4's, probe kernels, Qwen4's for 4-bit files, Muse's, Qwen4's for files with NVFP4 experts, Qwen4's for
/// 3-bit files, Qwen4's for files with experts in i-quants, Qwen4's for files with mixed experts, DeepSeek's, Qwen4's for Flash-Next,
/// Qwen4's for any format, NemoChonk's for any format, NemoChonk's for files with experts in i-quants, Qwen3.8-Flash-Next in any of the
/// common formats, DeepSeek's for mixed formats, NemoChonk's for mixed i-quant files, Gemma's, Gemma's for 26B-A4B, their draft models',
/// Hy4's, Agnes 3.1 Flash's in any format), one entry per chip build.rs compiled for.
type Code = (&'static str, &'static [u8], &'static [u8], &'static [u8], &'static [u8], &'static [u8], &'static [u8], &'static [u8], &'static [u8], &'static [u8], &'static [u8], &'static [u8], &'static [u8], &'static [u8], &'static [u8], &'static [u8], &'static [u8], &'static [u8], &'static [u8], &'static [u8], &'static [u8], &'static [u8], &'static [u8], &'static [u8]);
static CODES: &[Code] = include!(concat!(env!("OUT_DIR"), "/codes.rs"));
/// The kernels of `probe` for every chip, for the test in takes.rs.
#[cfg(test)]
pub fn probes() -> impl Iterator<Item = &'static [u8]> { CODES.iter().map(|c| c.3) }

/// `siblings`: how many graphics units HIP sees, with this one.
pub struct Gpu { index: i32, siblings: i32, /// compute units
    pub units: u32, pub name: String, pub chip: String, pub total: usize, pub integrated: bool, pub luid: u64, pub pci: String }
static GPU: OnceLock<Gpu> = OnceLock::new();
/// The graphics card in use.
pub fn gpu() -> &'static Gpu { GPU.get().expect("hip::init was not called") }
/// The card's PCI address, such as "0000:07:00.0"; empty if the runtime does not say.
fn pci_of(index: i32) -> String {
    let mut s = [0u8; 32];
    if unsafe { (api().hipDeviceGetPCIBusId)(s.as_mut_ptr() as *mut c_char, s.len() as i32, index) } != 0 { return String::new(); }
    String::from_utf8_lossy(&s).trim_end_matches('\0').to_ascii_lowercase()
}
impl Gpu {
    fn all() -> Vec<Gpu> {
        let mut n = 0;
        if unsafe { (api().hipGetDeviceCount)(&mut n) } != 0 { return vec![]; }
        (0..n).filter_map(|index| {
            // hipDeviceProp_tR0600 has 1472 bytes; the places of the fields used here are from hip_runtime_api.h of ROCm 10.2
            let mut p = [0u64; 512];
            if unsafe { (api().hipGetDevicePropertiesR0600)(p.as_mut_ptr() as _, index) } != 0 { return None; }
            let b = unsafe { std::slice::from_raw_parts(p.as_ptr() as *const u8, 4096) };
            let text = |at: usize| b[at..at + 256].iter().take_while(|&&c| c != 0).map(|&c| c as char).collect::<String>();
            let chip = text(1160).split(':').next().unwrap().to_string(); // without ":xnack-" and the like
            Some(Gpu { index, siblings: n, units: u32::from_le_bytes(b[388..392].try_into().unwrap()), name: text(0), chip, total: p[36] as usize, integrated: b[396..400] != [0; 4], luid: p[34], pci: pci_of(index) })
        }).collect()
    }
    fn codes(&self) -> Option<&'static Code> { CODES.iter().find(|c| c.0 == self.chip) }
    /// Whether the matrix units are of the RDNA 4 kind (or, in the test build, act like it).
    pub fn rdna4(&self) -> bool { cfg!(feature = "as-rdna4") || self.chip.starts_with("gfx12") }
    /// Whether there are no matrix units (or, in the test build, as if).
    pub fn rdna2(&self) -> bool { cfg!(feature = "as-rdna2") || self.chip.starts_with("gfx103") }
    pub fn family(&self) -> &'static str { if self.chip.starts_with("gfx12") { "RDNA 4" } else if self.chip.starts_with("gfx103") { "RDNA 2" } else if self.chip.starts_with("gfx115") { "RDNA 3.5" } else { "RDNA 3" } }
    pub fn nemochonk(&self) -> &'static [u8] { self.codes().unwrap().1 }
    pub fn qwen4(&self) -> &'static [u8] { self.codes().unwrap().2 }
    pub fn qwen4k(&self) -> &'static [u8] { self.codes().unwrap().4 }
    pub fn qwen4k3(&self) -> &'static [u8] { self.codes().unwrap().7 }
    pub fn qwen4km(&self) -> &'static [u8] { self.codes().unwrap().9 }
    pub fn muse(&self) -> &'static [u8] { self.codes().unwrap().5 }
    pub fn qwen4n(&self) -> &'static [u8] { self.codes().unwrap().6 }
    pub fn qwen4i(&self) -> &'static [u8] { self.codes().unwrap().8 }
    pub fn deepseek(&self) -> &'static [u8] { self.codes().unwrap().10 }
    pub fn qwen4f(&self) -> &'static [u8] { self.codes().unwrap().11 }
    pub fn qwen4a(&self) -> &'static [u8] { self.codes().unwrap().12 }
    pub fn nemochonka(&self) -> &'static [u8] { self.codes().unwrap().13 }
    /// For files with experts in i-quants.
    pub fn nemochonki(&self) -> &'static [u8] { self.codes().unwrap().14 }
    /// For files with experts in i-quants beside others in Q2_K to Q8_0 or MXFP4.
    pub fn nemochonkm(&self) -> &'static [u8] { self.codes().unwrap().17 }
    /// Qwen3.8-Flash-Next in any of the common formats, see qwen4/any.rs
    pub fn qwen4g(&self) -> &'static [u8] { self.codes().unwrap().15 }
    /// DeepSeek with experts in IQ1_S, IQ2_S or IQ3_XXS, see deepseek/raw.rs
    pub fn deepseekm(&self) -> &'static [u8] { self.codes().unwrap().16 }
    /// Gemma 4's: 31B, and 26B-A4B
    pub fn gemma(&self) -> &'static [u8] { self.codes().unwrap().18 }
    pub fn gemmax(&self) -> &'static [u8] { self.codes().unwrap().19 }
    /// and their draft models'
    pub fn gemmad(&self, experts: bool) -> &'static [u8] { let c = self.codes().unwrap(); if experts { c.21 } else { c.20 } }
    /// Hy4.1-flash
    pub fn hy4(&self) -> &'static [u8] { self.codes().unwrap().22 }
    /// Agnes 3.1 Flash in any of the common formats
    pub fn qwen4h(&self) -> &'static [u8] { self.codes().unwrap().23 }
    /// Rows that a group of the narrow passes in kernels/mix.h calculates: 16 MIX_Q. Whoever launches more groups than rows / this reads behind the weights (#276).
    pub fn mix_rows(&self) -> usize { if self.rdna2() { 64 } else { 32 } }
    pub fn probe(&self) -> &'static [u8] { self.codes().unwrap().3 }
}
/// The card to use: the wanted one, else the largest supported one, graphics inside a processor last.
fn choose(want: Option<usize>, all: Vec<Gpu>, built: impl Fn(&str) -> bool) -> Result<Gpu, String> {
    // a build is for the cards of the PC it was made on, unless PYROCLAST_CHIPS said otherwise
    let known = |c: &str| env!("PYROCLAST_ALL_CHIPS").split(',').any(|k| k == c);
    let missing = all.iter().find(|g| want.map_or(true, |n| n == g.index as usize) && !built(&g.chip) && known(&g.chip)).map(|g| g.chip.clone());
    let list = all.iter().map(|g| format!("\n  --gpu {}  {} ({}, {:.0} GiB){}", g.index, g.name, g.chip, g.total as f64 / (1u64 << 30) as f64, if built(&g.chip) { "" } else if known(&g.chip) { "  not in this build" } else { "  not supported" })).collect::<String>();
    let chips = CODES.iter().map(|c| c.0).collect::<Vec<_>>().join(", ");
    let none = || match &missing {
        Some(c) => format!("this program was built for {chips} only, not for the card in this PC. Set PYROCLAST_CHIPS={c} and run cargo build --release again. Found:{list}"),
        None => format!("no supported graphics card. This program has GPU code for {chips} (Pyroclast supports RDNA 2, 3 and 4). Found:{}", if list.is_empty() { " no AMD card at all" } else { &list }),
    };
    match want {
        Some(n) => {
            let g = all.into_iter().find(|g| g.index as usize == n).ok_or_else(|| format!("--gpu {n}: there is no such card. Found:{list}"))?;
            if built(&g.chip) { Ok(g) } else { Err(none()) }
        }
        None => all.into_iter().filter(|g| built(&g.chip)).max_by_key(|g| (!g.integrated, g.total, -g.index)).ok_or_else(none),
    }
}

/// Whether the cards that Pyroclast can use are all RDNA 2. The numbers are Linux's gfx_target_version: 100300 for gfx1030, 0 for a processor.
/// Older graphics do not count: Pyroclast never takes them, and many Ryzens have some inside (90012).
#[cfg(any(test, not(windows)))]
fn only_rdna2(versions: &[u32]) -> bool { let mut v = versions.iter().filter(|&&v| v >= 100300).peekable(); v.peek().is_some() && v.all(|v| v / 100 == 1003) }
/// On Linux, prompts hung on an RDNA 2 card in most runs, but in none of ten with a single hardware queue (issue 32; the cause is not known).
/// The runtime reads this when it is loaded. Someone's own setting stays.
#[cfg(not(windows))]
fn settle_queues() {
    if std::env::var_os("GPU_MAX_HW_QUEUES").is_some() { return; }
    let Ok(nodes) = std::fs::read_dir("/sys/class/kfd/kfd/topology/nodes") else { return };
    let v: Vec<u32> = nodes.flatten().filter_map(|n| std::fs::read_to_string(n.path().join("properties")).ok()?.lines().find_map(|l| l.strip_prefix("gfx_target_version ")?.trim().parse().ok())).collect();
    if only_rdna2(&v) { std::env::set_var("GPU_MAX_HW_QUEUES", "1"); crate::logging::info_err(format!("RDNA 2 on Linux: one hardware queue, because prompts can hang with more (GPU_MAX_HW_QUEUES changes it)")); }
}
/// Whether all streams share one hardware queue (Linux; on Windows a record is what sends off the work before it): then an event recorded after a copy holds up the kernels of every stream until the copy is done.
pub fn one_queue() -> bool { static ONE: OnceLock<bool> = OnceLock::new(); *ONE.get_or_init(|| cfg!(target_os = "linux") && std::env::var("GPU_MAX_HW_QUEUES").is_ok_and(|v| v.trim() == "1")) }
#[cfg(test)]
#[test] fn finds_rdna2_alone() {
    for (v, want) in [(&[0, 100300][..], true), (&[0, 100302, 100301], true), (&[0, 110000], false), (&[0, 100300, 110000], false), (&[0, 120001], false), (&[0, 90010], false), (&[90012, 100301], true), (&[90012, 110000], false), (&[0], false), (&[], false)] { assert_eq!(only_rdna2(v), want, "{v:?}"); }
}
pub fn init(want: Option<usize>) -> Result<(), String> {
    if API.get().is_some() { return Ok(()); }
    #[cfg(not(windows))] settle_queues();
    #[cfg(windows)]
    let m = {
        use std::os::windows::ffi::OsStrExt;
        let dll = match rocm_dir() { Some(d) => d.join("bin").join("amdhip64_7.dll"), None => Path::new("amdhip64_7.dll").to_path_buf() };
        let w: Vec<u16> = dll.as_os_str().encode_wide().chain([0]).collect();
        // 0x1100 = LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS: its own folder first.
        let m = unsafe { LoadLibraryExW(w.as_ptr(), null_mut(), if dll.is_absolute() { 0x1100 } else { 0 }) };
        if m.is_null() { return Err(format!("cannot load {} (Windows error {})", dll.display(), unsafe { GetLastError() })); }
        m
    };
    #[cfg(not(windows))]
    let m = {
        let open = |lib: &Path| {
            let c = CString::new(lib.to_string_lossy().into_owned()).unwrap();
            // RTLD_NOW: everything resolved up front; $ORIGIN lets the runtime find the libraries beside it.
            unsafe { dlopen(c.as_ptr(), RTLD_NOW) }
        };
        let mut lib = std::env::var_os("PYROCLAST_HIP").map(PathBuf::from).or_else(|| hip_library_in(&rocm_dir()?)).unwrap_or("libamdhip64.so.7".into());
        let mut m = open(&lib);
        // a distribution has it among its own libraries: the name without a number comes only with the files for developers
        if m.is_null() && lib == Path::new("libamdhip64.so.7") { lib = "libamdhip64.so".into(); m = open(&lib); }
        if m.is_null() {
            let why = unsafe { dlerror() };
            let why = if why.is_null() { "unknown error".into() } else { unsafe { CStr::from_ptr(why) }.to_string_lossy().into_owned() };
            return Err(format!("cannot load {} ({why})", lib.display()));
        }
        m
    };
    unsafe {
        let a = Api::load(m)?;
        let _ = API.set(a);
        try_ck((api().hipInit)(0), "hipInit").map_err(|e| e + &no_card())?;
        let _ = GPU.set(choose(want, Gpu::all(), |chip| CODES.iter().any(|c| c.0 == chip))?);
        #[cfg(not(windows))]
        if gpu().chip.starts_with("gfx103") && std::env::var_os("GPU_MAX_HW_QUEUES").is_none() { crate::logging::info_err(format!("RDNA 2 on Linux: if a prompt hangs, set the environment variable GPU_MAX_HW_QUEUES to 1 and start again")); }
        try_ck((api().hipSetDevice)(gpu().index), "hipSetDevice")?;
        (api().hipFree)(null_mut()); // warms up the context: the first hipMemGetInfo can fail without it
    }
    Ok(())
}

/// Whether reading a prompt may copy busy experts from the staging ring to slots of their own size, inside the card. Only files with experts of
/// several sizes need that; others swap slot numbers. PYROCLAST_CARD_COPIES=off leaves it out, and the experts come from RAM again: with these copies an
/// RX 6800 XT under Windows dropped off the PCIe bus within minutes, without them it did not. The cause is not known.
pub fn card_copies() -> bool { static ON: OnceLock<bool> = OnceLock::new(); *ON.get_or_init(|| copies(std::env::var("PYROCLAST_CARD_COPIES").ok().as_deref())) }
fn copies(asked: Option<&str>) -> bool { !matches!(asked.map(str::trim), Some("off" | "0")) }
#[cfg(test)]
#[test] fn copies_unless_switched_off() { for (asked, want) in [(None, true), (Some(""), true), (Some("on"), true), (Some("off"), false), (Some("0"), false)] { assert_eq!(copies(asked), want, "{asked:?}"); } }

/// Every thread that calls HIP binds the device once.
pub fn bind_thread() { ck(unsafe { (api().hipSetDevice)(gpu().index) }, "hipSetDevice"); }

pub fn mem_info() -> (usize, usize) {
    let (mut f, mut t) = (0usize, 0usize);
    ck(unsafe { (api().hipMemGetInfo)(&mut f, &mut t) }, "hipMemGetInfo");
    (f, t)
}
pub fn try_malloc(n: usize) -> Result<Ptr, String> {
    let mut p = null_mut();
    try_ck(unsafe { (api().hipMalloc)(&mut p, n) }, "hipMalloc")?;
    Ok(p as Ptr)
}
pub fn malloc(n: usize) -> Ptr { try_malloc(n).unwrap_or_else(|e| panic!("{e} ({:.1} MiB)", n as f64 / 1048576.0)) }
pub fn free(p: Ptr) { ck(unsafe { (api().hipFree)(p as H) }, "hipFree"); }

/// The groups (tokens, weight rows) of a prompt's multiplication, and whether neighbouring groups go along the rows: then they share the
/// tokens they read, otherwise the weights. The shorter side goes first, so that the groups that run at once share both.
pub fn tiles(tokens: usize, rows: usize) -> ((u32, u32), bool) { tiles_of(tokens, rows, 128, 128) }
/// The same for groups of `tt` tokens x `rr` rows.
pub fn tiles_of(tokens: usize, rows: usize, tt: usize, rr: usize) -> ((u32, u32), bool) {
    let (t, r) = (tokens.div_ceil(tt) as u32, rows.div_ceil(rr) as u32);
    if r <= 2 * t { ((r, t), true) } else { ((t, r), false) }
}

/// On Linux HIP's page-lock lets the kernel still swap or move the pages, and amdgpu stops the card each time (issue 220, which found this and how
/// to help). mlock keeps them in RAM. Without the right to lock so much (`ulimit -l`) all works as before, and the start says so once.
#[cfg(target_os = "linux")]
fn keep_in_ram(p: *mut u8, n: usize) {
    extern "C" { fn mlock(p: *const c_void, n: usize) -> i32; }
    static TOLD: std::sync::Once = std::sync::Once::new();
    if unsafe { mlock(p as _, n) } != 0 {
        let why = std::io::Error::last_os_error();
        TOLD.call_once(|| crate::logging::warn(format!("Linux may still swap out RAM that the graphics card reads, which makes answers slow when RAM is short: {why}. Allow it to be locked with \"ulimit -l unlimited\", or LimitMEMLOCK=infinity in a systemd unit")));
    }
}
#[cfg(not(target_os = "linux"))]
fn keep_in_ram(_: *mut u8, _: usize) {}

/// Page-locked host memory. `coherent`: GPU and CPU see each other's writes while a kernel runs.
pub fn host_alloc(n: usize, coherent: bool) -> *mut u8 { try_host_alloc(n, coherent).unwrap_or_else(|e| panic!("{e} ({:.1} MiB)", n as f64 / 1048576.0)) }
pub fn try_host_alloc(n: usize, coherent: bool) -> Result<*mut u8, String> {
    let mut p = null_mut();
    try_ck(unsafe { (api().hipHostMalloc)(&mut p, n, if coherent { 0x4000_0000 } else { 0x8000_0000 }) }, "hipHostMalloc")?;
    unsafe { std::ptr::write_bytes(p as *mut u8, 0, n) };
    keep_in_ram(p as *mut u8, n);
    Ok(p as *mut u8)
}
pub fn host_free(p: *mut u8) { ck(unsafe { (api().hipHostFree)(p as H) }, "hipHostFree"); }
pub fn host_register(p: *mut u8, n: usize) -> Result<Ptr, String> {
    try_ck(unsafe { (api().hipHostRegister)(p as H, n, 2) }, "hipHostRegister")?; // 2 = mapped
    keep_in_ram(p, n);
    let mut d = null_mut();
    try_ck(unsafe { (api().hipHostGetDevicePointer)(&mut d, p as H, 0) }, "hipHostGetDevicePointer")?;
    Ok(d as Ptr)
}
/// The address under which the GPU sees page-locked RAM.
pub fn device_ptr(p: *const u8) -> Result<Ptr, String> {
    let mut d: H = std::ptr::null_mut();
    try_ck(unsafe { (api().hipHostGetDevicePointer)(&mut d, p as H, 0) }, "hipHostGetDevicePointer")?;
    Ok(d as Ptr)
}
pub fn host_unregister(p: *mut u8) { ck(unsafe { (api().hipHostUnregister)(p as H) }, "hipHostUnregister"); }

/// The way into VRAM for RAM that Windows did not let us page-lock: piece by piece through a small page-locked ring.
/// Always for the same stream: a half of the ring is free again once that stream has passed the event at its end.
pub struct Ferry { ring: *mut u8, passed: [Event; 2], at: Cell<usize> }
impl Ferry {
    const PIECE: usize = 4 << 20;
    const HALF: usize = 4; // pieces
    pub fn new() -> Ferry { Ferry { ring: host_alloc(2 * Self::HALF * Self::PIECE, false), passed: [Event::new(), Event::new()], at: Cell::new(0) } }
    pub fn copy_h2d(&self, s: &Stream, dst: Ptr, src: *const u8, n: usize) {
        for from in (0..n).step_by(Self::PIECE) {
            let (i, n) = (self.at.get(), Self::PIECE.min(n - from));
            let half = i / Self::HALF;
            if i % Self::HALF == 0 { self.passed[half].wait(); } // returns at once the first time round
            let p = unsafe { self.ring.add(i * Self::PIECE) };
            unsafe { std::ptr::copy_nonoverlapping(src.add(from), p, n) };
            s.copy_h2d(dst + from as Ptr, p, n);
            if i % Self::HALF == Self::HALF - 1 { s.record(self.passed[half]); }
            self.at.set((i + 1) % (2 * Self::HALF));
        }
    }
}

#[derive(Clone, Copy)]
pub struct Stream(H);
unsafe impl Send for Stream {}
unsafe impl Sync for Stream {}
#[derive(Clone, Copy)]
pub struct Event(H);
unsafe impl Send for Event {}
unsafe impl Sync for Event {}
/// `takes`: how many bytes of arguments, see takes.rs; 0 if that is not known.
#[derive(Clone, Copy, PartialEq)]
pub struct Kernel { f: H, takes: usize }
unsafe impl Send for Kernel {}
unsafe impl Sync for Kernel {}

impl Event {
    pub fn new() -> Event {
        let mut e = null_mut();
        ck(unsafe { (api().hipEventCreateWithFlags)(&mut e, 2) }, "hipEventCreate"); // 2 = no timing
        Event(e)
    }
    pub fn done(&self) -> bool { unsafe { (api().hipEventQuery)(self.0) == 0 } }
    pub fn free(self) { ck(unsafe { (api().hipEventDestroy)(self.0) }, "hipEventDestroy"); }
    pub fn wait(&self) { ck(unsafe { (api().hipEventSynchronize)(self.0) }, "hipEventSynchronize"); }
}
/// A set of events freed when it goes out of scope, also on an error.
pub struct Events<const N: usize>(pub [Event; N]);
impl<const N: usize> Events<N> {
    pub fn new() -> Self { Events(std::array::from_fn(|_| Event::new())) }
}
impl<const N: usize> Drop for Events<N> {
    fn drop(&mut self) { for e in self.0 { e.free(); } }
}

/// An event that is recorded again and again while others still wait for it. On Linux several take turns, so that none is recorded again
/// while it is pending and `record` does not have to wait; on Windows it is a single one.
pub struct Relay { events: Vec<Event>, now: Cell<usize> }
impl Relay {
    const TURNS: usize = if cfg!(any(target_os = "linux", feature = "as-linux")) { 16 } else { 1 };
    pub fn new() -> Relay { Relay { events: (0..Self::TURNS).map(|_| Event::new()).collect(), now: Cell::new(0) } }
    pub fn record(&self, s: &Stream) {
        self.now.set((self.now.get() + 1) % Self::TURNS);
        s.record(self.events[self.now.get()]);
    }
    /// The one recorded last.
    pub fn last(&self) -> Event { self.events[self.now.get()] }
}

impl Stream {
    /// For code that takes a stream and will not use it.
    pub fn nowhere() -> Stream { Stream(std::ptr::null_mut()) }
    pub fn new() -> Stream {
        let mut s = null_mut();
        ck(unsafe { (api().hipStreamCreateWithFlags)(&mut s, 1) }, "hipStreamCreate");
        Stream(s)
    }
    pub fn sync(&self) { ck(unsafe { (api().hipStreamSynchronize)(self.0) }, "hipStreamSynchronize"); }
    /// Records `e`; on Windows this is also what hands the queued work to the GPU.
    pub fn record(&self, e: Event) {
        // HIP 7.1 leaves re-recording a pending event undefined. Synchronizing a
        // newly created event returns immediately.
        #[cfg(any(target_os = "linux", feature = "as-linux"))]
        e.wait();
        ck(unsafe { (api().hipEventRecord)(e.0, self.0) }, "hipEventRecord");
    }
    /// Hands the queued work to the GPU, by recording an event nobody waits for: `e` on Windows. On Linux one of 32 markers, so that the
    /// wait in `record` is for the marker of 32 calls ago and not for the one just queued.
    pub fn hand_over(&self, e: Event) {
        #[cfg(not(any(target_os = "linux", feature = "as-linux")))]
        self.record(e);
        #[cfg(any(target_os = "linux", feature = "as-linux"))]
        {
            static MARKS: OnceLock<[Event; 32]> = OnceLock::new();
            static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let _ = e;
            self.record(MARKS.get_or_init(|| std::array::from_fn(|_| Event::new()))[NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 32]);
        }
    }
    pub fn wait_event(&self, e: Event) { ck(unsafe { (api().hipStreamWaitEvent)(self.0, e.0, 0) }, "hipStreamWaitEvent"); }
    pub fn copy_h2d(&self, dst: Ptr, src: *const u8, n: usize) { ck(unsafe { (api().hipMemcpyAsync)(dst as H, src as H, n, 1, self.0) }, "copy to GPU"); }
    pub fn copy_d2h(&self, dst: *mut u8, src: Ptr, n: usize) { ck(unsafe { (api().hipMemcpyAsync)(dst as H, src as H, n, 2, self.0) }, "copy from GPU"); }
    pub fn copy_d2d(&self, dst: Ptr, src: Ptr, n: usize) { ck(unsafe { (api().hipMemcpyAsync)(dst as H, src as H, n, 3, self.0) }, "copy on GPU"); }
    pub fn zero(&self, dst: Ptr, n: usize) { self.fill(dst, 0, n); }
    pub fn fill(&self, dst: Ptr, byte: u8, n: usize) { ck(unsafe { (api().hipMemsetAsync)(dst as H, byte as i32, n, self.0) }, "hipMemset"); }

    /// Launches `groups` workgroups of `local` threads. `args` is a #[repr(C)] struct laid out like the kernel's parameters.
    pub fn launch<A: Copy>(&self, k: Kernel, groups: (u32, u32), local: u32, args: &A) {
        if groups.0 == 0 || groups.1 == 0 { return; }
        let mut size = std::mem::size_of::<A>();
        assert!(size >= k.takes, "a kernel takes {} bytes of arguments, but {} has only {size}: its fields do not match those in the kernel", k.takes, std::any::type_name::<A>());
        // HIP_LAUNCH_PARAM_BUFFER_POINTER, ..._SIZE, END
        let mut extra: [*mut c_void; 5] = [1 as _, args as *const A as _, 2 as _, &mut size as *mut usize as _, 3 as _];
        ck(unsafe {
            (api().hipModuleLaunchKernel)(k.f, groups.0, groups.1, 1, local, 1, 1, 0, self.0, null_mut(), extra.as_mut_ptr())
        }, "kernel launch");
    }
}

pub struct Module { m: H, takes: std::collections::HashMap<String, usize> }
unsafe impl Send for Module {}
unsafe impl Sync for Module {}
impl Module {
    pub fn load(code: &[u8]) -> Result<Module, String> {
        // A build with PYROCLAST_KERNELS embeds the kernels it did not build empty; say so instead of a HIP error.
        if code.is_empty() {
            let included = match gpu().codes() {
                Some(c) => [("nemochonk", c.1), ("qwen4", c.2), ("probe", c.3), ("qwen4k", c.4), ("muse", c.5), ("qwen4n", c.6), ("qwen4k3", c.7), ("qwen4i", c.8), ("qwen4km", c.9), ("deepseek", c.10), ("qwen4f", c.11), ("qwen4a", c.12), ("nemochonka", c.13), ("nemochonki", c.14), ("qwen4g", c.15), ("deepseekm", c.16), ("nemochonkm", c.17), ("qwen4h", c.23)]
                    .iter().filter(|(_, code)| !code.is_empty()).map(|(name, _)| *name).collect::<Vec<_>>().join(", "),
                None => String::new(),
            };
            return Err(format!("this build does not contain the GPU kernels for this model: it was built with PYROCLAST_KERNELS (included: {included}). Rebuild without PYROCLAST_KERNELS, or add the kernels this model needs"));
        }
        let mut m = null_mut();
        try_ck(unsafe { (api().hipModuleLoadData)(&mut m, code.as_ptr() as _) }, "hipModuleLoadData")?;
        Ok(Module { m, takes: crate::takes::of(code) })
    }
    /// A kernel that not every build of a model's kernels has.
    pub fn find(&self, name: &str) -> Option<Kernel> {
        let (mut f, c) = (null_mut(), CString::new(name).unwrap());
        (unsafe { (api().hipModuleGetFunction)(&mut f, self.m, c.as_ptr()) } == 0 && !f.is_null()).then(|| self.kernel(f, name))
    }
    pub fn get(&self, name: &str) -> Kernel {
        // A prompt's kernel may have a twin that gives the same numbers sooner (`gemm_ahead` in kernels/gemm.h). PYROCLAST_AHEAD=0 leaves it out.
        if name.starts_with("p_") && std::env::var("PYROCLAST_AHEAD").as_deref() != Ok("0") {
            if let Some(twin) = self.find(&format!("{name}_ahead")) { return twin; }
        }
        let (mut f, c) = (null_mut(), CString::new(name).unwrap());
        ck(unsafe { (api().hipModuleGetFunction)(&mut f, self.m, c.as_ptr()) }, name);
        self.kernel(f, name)
    }
    fn kernel(&self, f: H, name: &str) -> Kernel { Kernel { f, takes: self.takes.get(name).copied().unwrap_or(0) } }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn g(index: i32, chip: &str, gib: usize, integrated: bool) -> Gpu { Gpu { index, siblings: 1, units: 48, name: format!("card {index}"), chip: chip.into(), total: gib << 30, integrated, luid: 0, pci: String::new() } }
    #[test] fn picks_the_right_card() {
        // every chip of a full build, so that a build with PYROCLAST_CHIPS passes too
        let built = |c: &str| ["gfx103", "gfx11", "gfx12"].iter().any(|p| c.starts_with(p)) && c != "gfx1036";
        let pick = |want, all| choose(want, all, built).map(|g| g.index);
        assert_eq!(pick(None, vec![g(0, "gfx1100", 24, false)]), Ok(0));
        assert_eq!(pick(None, vec![g(0, "gfx1036", 48, true), g(1, "gfx1100", 16, false)]), Ok(1)); // a Ryzen's own graphics are RDNA 2
        assert_eq!(pick(None, vec![g(0, "gfx1103", 48, true), g(1, "gfx1102", 8, false), g(2, "gfx1100", 20, false)]), Ok(2));
        assert_eq!(pick(None, vec![g(0, "gfx1100", 24, false), g(1, "gfx1101", 24, false)]), Ok(0)); // equal: the first one
        assert_eq!(pick(Some(1), vec![g(0, "gfx1100", 24, false), g(1, "gfx1101", 16, false)]), Ok(1));
        assert!(pick(Some(5), vec![g(0, "gfx1100", 24, false)]).unwrap_err().contains("no such card"));
        assert_eq!(pick(None, vec![g(0, "gfx1036", 48, true), g(1, "gfx1030", 16, false)]), Ok(1));
        assert_eq!(pick(None, vec![g(0, "gfx1030", 16, false), g(1, "gfx1100", 24, false)]), Ok(1));
        assert!(pick(None, vec![g(0, "gfx1036", 48, true)]).unwrap_err().contains("not supported")); // never the small one by accident
        assert!(pick(None, vec![g(0, "gfx1012", 8, false)]).unwrap_err().contains("not supported"));
        assert!(pick(None, vec![]).unwrap_err().contains("no AMD card"));
    }
}
