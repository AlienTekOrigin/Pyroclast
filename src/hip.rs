#![allow(dead_code)]
// The slice of the HIP runtime Pyroclast uses, loaded at run time (amdhip64_7.dll on Windows, libamdhip64.so on Linux; nothing is linked).
use std::cell::Cell;
use std::ffi::{c_char, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::ptr::null_mut;
use std::sync::OnceLock;

use crate::lists::{self, Lane};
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
    hipGetDevice: fn(*mut i32);
    hipGetDeviceCount: fn(*mut i32);
    hipGetDevicePropertiesR0600: fn(*mut c_void, i32);
    hipDeviceCanAccessPeer: fn(*mut i32, i32, i32);
    hipDeviceEnablePeerAccess: fn(i32, u32);
    hipDeviceSynchronize: fn();
    hipDeviceGetPCIBusId: fn(*mut c_char, i32, i32);
    hipMemGetInfo: fn(*mut usize, *mut usize);
    hipMalloc: fn(*mut H, usize);
    hipExtMallocWithFlags: fn(*mut H, usize, u32);
    hipFree: fn(H);
    hipHostMalloc: fn(*mut H, usize, u32);
    hipHostFree: fn(H);
    hipHostRegister: fn(H, usize, u32);
    hipHostUnregister: fn(H);
    hipHostGetDevicePointer: fn(*mut H, H, u32);
    hipStreamCreateWithFlags: fn(*mut H, u32);
    hipStreamDestroy: fn(H);
    hipStreamSynchronize: fn(H);
    hipStreamWaitEvent: fn(H, H, u32);
    hipEventCreateWithFlags: fn(*mut H, u32);
    hipEventDestroy: fn(H);
    hipEventRecord: fn(H, H);
    hipEventQuery: fn(H);
    hipEventSynchronize: fn(H);
    hipMemcpyAsync: fn(H, H, usize, i32, H);
    hipMemcpyPeerAsync: fn(H, i32, H, i32, usize, H);
    hipMemsetAsync: fn(H, i32, usize, H);
    hipModuleLoadData: fn(*mut H, *const c_void);
    hipModuleUnload: fn(H);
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
        let several = match GPU.get() { Some(g) if r == 719 && std::env::var_os("HIP_VISIBLE_DEVICES").is_none() && g.siblings > 1 => format!("\nThis PC has {} AMD graphics units. On one such PC this went away once HIP saw only the card: set the environment variable HIP_VISIBLE_DEVICES to {}.", g.siblings, g.index), _ => String::new() };
        let hint = if r == 719 && crate::mem::MUCH.load(std::sync::atomic::Ordering::Relaxed) { "\nIf this happens at every start: some PCs do not cope with so much page-locked RAM. Set the environment variable PYROCLAST_LOCK to the most GiB to\nlock, for example 16, or 0. That is slower, but the answers are as good." } else { "" };
        panic!("HIP {what} failed: {s} ({r}){several}{hint}");
    }
}
fn try_ck(r: i32, what: &str) -> Result<(), String> {
    if r == 0 { return Ok(()); }
    let s = unsafe { CStr::from_ptr((api().hipGetErrorString)(r)) }.to_string_lossy().into_owned();
    Err(format!("HIP {what}: {s} ({r})"))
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
/// 3-bit files, Qwen4's for files with experts in i-quants, Qwen4's for files with mixed experts, DeepSeek's, Flash-Next's, Qwen4's and
/// NemoChonk's for files in any other formats, and NemoChonk's two once more for keys and values in NVFP4), one entry per chip build.rs compiled for.
type Code = (&'static str, &'static [u8], &'static [u8], &'static [u8], &'static [u8], &'static [u8], &'static [u8], &'static [u8], &'static [u8], &'static [u8], &'static [u8], &'static [u8], &'static [u8], &'static [u8], &'static [u8], &'static [u8]);
static CODES: &[Code] = include!(concat!(env!("OUT_DIR"), "/codes.rs"));

/// `siblings`: how many graphics units HIP sees, with this one.
#[derive(Clone)]
pub struct Gpu { pub index: i32, siblings: i32, pub name: String, pub chip: String, pub total: usize, pub integrated: bool, pub luid: u64, pub pci: String }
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
            Some(Gpu { index, siblings: n, name: text(0), chip, total: p[36] as usize, integrated: b[396..400] != [0; 4], luid: p[34], pci: pci_of(index) })
        }).collect()
    }
    fn codes(&self) -> Option<&'static Code> { CODES.iter().find(|c| c.0 == self.chip) }
    /// Whether this checkout contains kernels for the card's chip.
    pub fn supported(&self) -> bool { self.codes().is_some() }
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
    /// The same two with keys and values in NVFP4 (--kv nvfp4).
    pub fn nemochonkv(&self) -> &'static [u8] { self.codes().unwrap().14 }
    pub fn nemochonkav(&self) -> &'static [u8] { self.codes().unwrap().15 }
    pub fn probe(&self) -> &'static [u8] { self.codes().unwrap().3 }
}

/// All cards visible to HIP, in device-index order. This is read-only and does not select a card.
pub fn gpu_list() -> Vec<Gpu> { Gpu::all() }
/// The metadata and compiled kernels of one explicit device, without changing the process-wide selection.
pub fn gpu_on(index: i32) -> Result<Gpu, String> {
    Gpu::all().into_iter().find(|g| g.index == index)
        .ok_or_else(|| format!("HIP device {index} does not exist; visible devices: {:?}", Gpu::all().iter().map(|g| g.index).collect::<Vec<_>>()))
}

/// The card to use: the wanted one, else the largest supported one, graphics inside a processor last.
fn choose(want: Option<usize>, all: Vec<Gpu>, built: impl Fn(&str) -> bool) -> Result<Gpu, String> {
    let list = all.iter().map(|g| format!("\n  --gpu {}  {} ({}, {:.0} GiB){}", g.index, g.name, g.chip, g.total as f64 / (1u64 << 30) as f64, if built(&g.chip) { "" } else { "  not supported" })).collect::<String>();
    let chips = CODES.iter().map(|c| c.0).collect::<Vec<_>>().join(", ");
    let none = || format!("no supported graphics card. This program has GPU code for {chips} (RDNA 2, 3 and 4). Found:{}", if list.is_empty() { " no AMD card at all" } else { &list });
    match want {
        Some(n) => {
            let g = all.into_iter().find(|g| g.index as usize == n).ok_or_else(|| format!("--gpu {n}: there is no such card. Found:{list}"))?;
            if built(&g.chip) { Ok(g) } else { Err(none()) }
        }
        None => all.into_iter().filter(|g| built(&g.chip)).max_by_key(|g| (!g.integrated, g.total, -g.index)).ok_or_else(none),
    }
}

/// Whether these are RDNA 2 cards only. The numbers are Linux's gfx_target_version: 100300 for gfx1030, 0 for a processor.
#[cfg(any(test, not(windows)))]
fn only_rdna2(versions: &[u32]) -> bool { let mut v = versions.iter().filter(|&&v| v > 0).peekable(); v.peek().is_some() && v.all(|v| v / 100 == 1003) }
/// On Linux, prompts hung on an RDNA 2 card in most runs, but in none of ten with a single hardware queue (issue 32; the cause is not known).
/// The runtime reads this when it is loaded. Someone's own setting stays.
#[cfg(not(windows))]
fn settle_queues() {
    if std::env::var_os("GPU_MAX_HW_QUEUES").is_some() { return; }
    let Ok(nodes) = std::fs::read_dir("/sys/class/kfd/kfd/topology/nodes") else { return };
    let v: Vec<u32> = nodes.flatten().filter_map(|n| std::fs::read_to_string(n.path().join("properties")).ok()?.lines().find_map(|l| l.strip_prefix("gfx_target_version ")?.trim().parse().ok())).collect();
    if only_rdna2(&v) { std::env::set_var("GPU_MAX_HW_QUEUES", "1"); eprintln!("  RDNA 2 on Linux: one hardware queue, because prompts can hang with more (GPU_MAX_HW_QUEUES changes it)"); }
}
#[cfg(test)]
#[test] fn finds_rdna2_alone() {
    for (v, want) in [(&[0, 100300][..], true), (&[0, 100302, 100301], true), (&[0, 110000], false), (&[0, 100300, 110000], false), (&[0, 120001], false), (&[0, 90010], false), (&[0], false), (&[], false)] { assert_eq!(only_rdna2(v), want, "{v:?}"); }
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
        let lib = if let Ok(p) = std::env::var("PYROCLAST_HIP") { PathBuf::from(p) }
            else { match rocm_dir().and_then(|d| hip_library_in(&d)) { Some(p) => p, None => PathBuf::from("libamdhip64.so") } };
        let c = CString::new(lib.to_string_lossy().into_owned()).unwrap();
        // RTLD_NOW: everything resolved up front; $ORIGIN lets the runtime find the libraries beside it.
        let m = unsafe { dlopen(c.as_ptr(), RTLD_NOW) };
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
        try_ck((api().hipInit)(0), "hipInit")?;
        let _ = GPU.set(choose(want, Gpu::all(), |chip| CODES.iter().any(|c| c.0 == chip))?);
        try_ck((api().hipSetDevice)(gpu().index), "hipSetDevice")?;
        (api().hipFree)(null_mut()); // warms up the context: the first hipMemGetInfo can fail without it
    }
    Ok(())
}

/// Binds the calling thread to an explicit HIP device.
pub fn bind_device(index: i32) -> Result<(), String> { try_ck(unsafe { (api().hipSetDevice)(index) }, "hipSetDevice") }

/// VRAM inboxes of the two-rank decode exchanges. Each card holds, in its own uncached VRAM, a flag, four slots the peer
/// writes over PCIe, and one more for its own partial; a rank only ever polls and reads local memory. Uncached because
/// gfx1100 returns stale L2 lines for peer writes otherwise. The pair is allocated once and lives as long as the process.
/// Every rank visits in the same order, and both sequences only count up, so they need no reset with a conversation.
/// `mask`: 1 = routed experts, 2 = dense down projections, 4 = vocabulary projection, 8 = linear attention by heads.
pub struct Inbox {
    pub base: [Ptr;2], pub stride: usize, pub mask: u32, pub count: [Ptr;2], pub shadow: Option<[Ptr;2]>,
    seq: [std::sync::atomic::AtomicU32;2],
}
pub static INBOX: OnceLock<Inbox> = OnceLock::new();
impl Inbox {
    pub fn visit(&self, rank:usize, bytes:usize) -> (Ptr,Ptr,Ptr,Ptr,Ptr,u32) {
        assert!(bytes<=self.stride);
        let v=self.seq[rank].fetch_add(1,std::sync::atomic::Ordering::Relaxed).wrapping_add(1);
        let at=256+(v%4) as Ptr*self.stride as Ptr;
        let local=self.base[rank]+256+4*self.stride as Ptr;
        (local,self.base[1-rank]+at,self.base[rank]+at,self.base[1-rank],self.base[rank],v)
    }
}
/// `usual`: the mask without PYROCLAST_TP_INBOX. Bit 8 splits the linear attention of decode passes.
pub fn init_inbox(dev:&[i32], usual:u32) -> Result<(),String> {
    let mask=match std::env::var("PYROCLAST_TP_INBOX").as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("vram") | Ok("auto") | Ok("") => usual,
        Ok("host") => 0,
        Ok(x) => x.parse::<u32>().ok().filter(|m| *m<16).ok_or("PYROCLAST_TP_INBOX must be vram or host")?,
        Err(e) => return Err(format!("PYROCLAST_TP_INBOX: {e}")),
    };
    if mask==0 {return Ok(())}
    let stride=if mask&12!=0 {4194304} else {98304};
    let mut base=[0;2];
    let mut count=[0;2]; // finished heads, in ordinary VRAM: atomics
    let mut old=0;
    try_ck(unsafe{(api().hipGetDevice)(&mut old)},"current device")?;
    let result=(|| -> Result<(),String>{
        for i in 0..2 {
            bind_device(dev[i])?;
            let mut can=0;
            try_ck(unsafe{(api().hipDeviceCanAccessPeer)(&mut can,dev[i],dev[1-i])},"peer access")?;
            if can==0 {return Err("no peer access".into());}
            let rc=unsafe{(api().hipDeviceEnablePeerAccess)(dev[1-i],0)};
            if rc!=704 { try_ck(rc,"enable peer")?; }
        }
        for i in 0..2 {
            bind_device(dev[i])?;
            let mut ptr=null_mut();
            let bytes=256+5*stride;
            try_ck(unsafe{(api().hipExtMallocWithFlags)(&mut ptr,bytes,3)},"uncached VRAM")?;
            base[i]=ptr as Ptr;
            let mut c=null_mut();
            try_ck(unsafe{(api().hipMalloc)(&mut c,256)},"inbox counter")?;
            count[i]=c as Ptr;
            try_ck(unsafe{(api().hipMemsetAsync)(c,0,256,null_mut())},"zero counter")?;
            try_ck(unsafe{(api().hipMemsetAsync)(ptr,0,bytes,null_mut())},"zero inbox")?;
            try_ck(unsafe{(api().hipDeviceSynchronize)()},"inbox ready")?;
        }
        Ok(())
    })();
    if let Err(e)=result {
        for i in 0..2 {for x in [base[i],count[i]] {if x!=0 {bind_device(dev[i])?;unsafe{(api().hipFree)(x as H);}}}}
        bind_device(old)?;
        eprintln!("  two-rank decode exchange: VRAM inboxes unavailable ({e}), using host memory");
        return Ok(());
    }
    bind_device(old)?;
    let shadow=(std::env::var("PYROCLAST_INBOX_CHECK").as_deref()==Ok("1"))
        .then(|| [host_alloc(4*stride,true) as Ptr,host_alloc(4*stride,true) as Ptr]);
    eprintln!("  two-rank decode exchange: VRAM inboxes (mask {mask}{})",if shadow.is_some() {", checked against host copies"} else {""});
    INBOX.set(Inbox{base,stride,mask,count,shadow,seq:Default::default()}).map_err(|_|"duplicate inbox".into())
}
/// The same for what two ranks exchange while they read a prompt: two slots of `slot` bytes in uncached VRAM on each card, filled by
/// the other one. A rank writes its next but one only after it got the next, which its peer sent when it was done with this one.
pub struct Big { base: [Ptr; 2], pub slot: usize, seq: [std::sync::atomic::AtomicU32; 2] }
pub static BIG: OnceLock<Big> = OnceLock::new();
impl Big {
    pub fn bytes(slot: usize) -> usize { 256 + 2 * slot }
    /// Where to send, where to receive, the peer's flag, the own flag, their value.
    pub fn visit(&self, rank: usize, bytes: usize) -> (Ptr, Ptr, Ptr, Ptr, u32) {
        assert!(bytes <= self.slot);
        let v = self.seq[rank].fetch_add(1, std::sync::atomic::Ordering::Relaxed).wrapping_add(1);
        let at = 256 + (v % 2) as Ptr * self.slot as Ptr;
        (self.base[1 - rank] + at, self.base[rank] + at, self.base[1 - rank], self.base[rank], v)
    }
}
/// After `init_inbox`, whose peer access it uses. PYROCLAST_TP_PROMPT=host: prompts go through RAM as before.
pub fn init_big(dev: &[i32], slot: usize) -> Result<(), String> {
    if INBOX.get().is_none() || std::env::var("PYROCLAST_TP_PROMPT").as_deref() == Ok("host") { return Ok(()); }
    let slot = slot.next_multiple_of(4096);
    let (mut base, mut old) = ([0; 2], 0);
    try_ck(unsafe { (api().hipGetDevice)(&mut old) }, "current device")?;
    for i in 0..2 {
        bind_device(dev[i])?;
        let mut ptr = null_mut();
        try_ck(unsafe { (api().hipExtMallocWithFlags)(&mut ptr, Big::bytes(slot), 3) }, "uncached VRAM for prompts")?;
        base[i] = ptr as Ptr;
        try_ck(unsafe { (api().hipMemsetAsync)(ptr, 0, Big::bytes(slot), null_mut()) }, "zero inbox")?;
        try_ck(unsafe { (api().hipDeviceSynchronize)() }, "inbox ready")?;
    }
    bind_device(old)?;
    eprintln!("  two-rank prompt exchange: VRAM inboxes, 2 x {:.0} MiB on each card", slot as f64 / 1048576.0);
    BIG.set(Big { base, slot, seq: Default::default() }).map_err(|_| "duplicate inbox".into())
}
/// VRAM inboxes of prompts split by rows (`chunk_rows` in nemochonk/graph.rs): one area per kind of message, each with a flag of its own
/// that only counts up. A sender's count of an area is the receiver's count of what it took from it, so both sides know every value.
pub struct Rows { base: [Ptr; 2], at: [usize; 5], pub half: usize, pub bytes: usize, sent: [[std::sync::atomic::AtomicU32; 6]; 2], taken: [[std::sync::atomic::AtomicU32; 6]; 2] }
pub static ROWS: OnceLock<Rows> = OnceLock::new();
impl Rows {
    fn place(&self, card: usize, area: usize, n: &std::sync::atomic::AtomicU32) -> (Ptr, Ptr, u32) {
        let v = n.fetch_add(1, std::sync::atomic::Ordering::Relaxed).wrapping_add(1);
        (self.base[card] + self.at.get(area).copied().unwrap_or(0) as Ptr, self.base[card] + (area * 256) as Ptr, v)
    }
    /// The next message from `rank`: where it goes in the peer's VRAM, the flag to raise there and its value.
    pub fn send(&self, rank: usize, area: usize) -> (Ptr, Ptr, u32) { self.place(1 - rank, area, &self.sent[rank][area]) }
    /// The next message to `rank`: where it will be, the flag to wait for and its value.
    pub fn take(&self, rank: usize, area: usize) -> (Ptr, Ptr, u32) { self.place(rank, area, &self.taken[rank][area]) }
}
/// After `init_inbox`, whose peer access it uses. `sizes`: bytes of each area, `half`: rows they are made for. PYROCLAST_ROWS=0: not at all.
pub fn init_rows(dev: &[i32], sizes: [usize; 5], half: usize) -> Result<(), String> {
    if INBOX.get().is_none() || std::env::var("PYROCLAST_ROWS").as_deref() == Ok("0") { return Ok(()); }
    let (mut base, mut at, mut bytes, mut old) = ([0; 2], [0; 5], 4096, 0);
    for (a, n) in at.iter_mut().zip(sizes) { *a = bytes; bytes += n.next_multiple_of(4096); }
    try_ck(unsafe { (api().hipGetDevice)(&mut old) }, "current device")?;
    for i in 0..2 {
        bind_device(dev[i])?;
        let mut ptr = null_mut();
        try_ck(unsafe { (api().hipExtMallocWithFlags)(&mut ptr, bytes, 3) }, "uncached VRAM for prompts")?;
        base[i] = ptr as Ptr;
        try_ck(unsafe { (api().hipMemsetAsync)(ptr, 0, bytes, null_mut()) }, "zero inbox")?;
        try_ck(unsafe { (api().hipDeviceSynchronize)() }, "inbox ready")?;
    }
    bind_device(old)?;
    eprintln!("  prompts split by rows: {:.0} MiB of VRAM inboxes on each card", bytes as f64 / 1048576.0);
    ROWS.set(Rows { base, at, half, bytes, sent: Default::default(), taken: Default::default() }).map_err(|_| "duplicate inbox".into())
}
/// Every legacy single-device thread that calls HIP binds the selected device once.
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
pub fn tiles(tokens: usize, rows: usize) -> ((u32, u32), bool) {
    let (t, r) = (tokens.div_ceil(128) as u32, rows.div_ceil(128) as u32);
    if r <= 2 * t { ((r, t), true) } else { ((t, r), false) }
}

/// Page-locked host memory. `coherent`: GPU and CPU see each other's writes while a kernel runs.
pub fn host_alloc(n: usize, coherent: bool) -> *mut u8 { try_host_alloc(n, coherent).unwrap_or_else(|e| panic!("{e} ({:.1} MiB)", n as f64 / 1048576.0)) }
pub fn try_host_alloc(n: usize, coherent: bool) -> Result<*mut u8, String> {
    let mut p = null_mut();
    try_ck(unsafe { (api().hipHostMalloc)(&mut p, n, if coherent { 0x4000_0000 } else { 0x8000_0000 }) }, "hipHostMalloc")?;
    unsafe { std::ptr::write_bytes(p as *mut u8, 0, n) };
    Ok(p as *mut u8)
}
pub fn host_free(p: *mut u8) { ck(unsafe { (api().hipHostFree)(p as H) }, "hipHostFree"); }
pub fn host_register(p: *mut u8, n: usize) -> Result<Ptr, String> {
    try_ck(unsafe { (api().hipHostRegister)(p as H, n, 2) }, "hipHostRegister")?; // 2 = mapped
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
    pub fn new() -> Ferry { Self::new_on(None) }
    /// A ferry whose passed events belong to an explicit device, like `Stream::new_on`.
    pub fn new_on(device: Option<i32>) -> Ferry { Ferry { ring: host_alloc(2 * Self::HALF * Self::PIECE, false), passed: [Event::new_on(device), Event::new_on(device)], at: Cell::new(0) } }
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
pub struct Stream(H, Option<i32>, Option<&'static Lane>);
unsafe impl Send for Stream {}
unsafe impl Sync for Stream {}
#[derive(Clone, Copy)]
pub struct Event(H, Option<i32>);
unsafe impl Send for Event {}
unsafe impl Sync for Event {}
#[derive(Clone, Copy, PartialEq)]
pub struct Kernel(H);
unsafe impl Send for Kernel {}
unsafe impl Sync for Kernel {}

impl Event {
    pub fn new() -> Event { Self::new_on(None) }
    /// An event owned by an explicit device. Legacy events use the selected device.
    pub fn new_on(device: Option<i32>) -> Event {
        if let Some(index) = device { if let Err(e) = bind_device(index) { panic!("{e}"); } }
        let mut e = null_mut();
        ck(unsafe { (api().hipEventCreateWithFlags)(&mut e, 2) }, "hipEventCreate"); // 2 = no timing
        Event(e, device)
    }
    fn bind(&self) { if let Some(index) = self.1 { if let Err(e) = bind_device(index) { panic!("{e}"); } } }
    pub fn done(&self) -> bool { self.bind(); unsafe { (api().hipEventQuery)(self.0) == 0 } }
    pub fn free(self) { self.bind(); ck(unsafe { (api().hipEventDestroy)(self.0) }, "hipEventDestroy"); }
    pub fn wait(&self) { self.bind(); ck(unsafe { (api().hipEventSynchronize)(self.0) }, "hipEventSynchronize"); }
}

/// An event that is recorded again and again while others still wait for it. On Linux several take turns, so that none is recorded again
/// while it is pending and `record` does not have to wait; on Windows it is a single one.
pub struct Relay { events: Vec<Event>, now: Cell<usize> }
impl Relay {
    const TURNS: usize = if cfg!(any(target_os = "linux", feature = "as-linux")) { 16 } else { 1 };
    pub fn new() -> Relay { Relay { events: (0..Self::TURNS).map(|_| Event::new()).collect(), now: Cell::new(0) } }
    /// A relay whose events belong to an explicit device, like `Stream::new_on`.
    pub fn new_on(device: Option<i32>) -> Relay { Relay { events: (0..Self::TURNS).map(|_| Event::new_on(device)).collect(), now: Cell::new(0) } }
    pub fn record(&self, s: &Stream) {
        self.now.set((self.now.get() + 1) % Self::TURNS);
        s.record(self.events[self.now.get()]);
    }
    /// The one recorded last.
    pub fn last(&self) -> Event { self.events[self.now.get()] }
}

impl Stream {
    /// For code that takes a stream and will not use it.
    pub fn nowhere() -> Stream { Stream(std::ptr::null_mut(), None, None) }
    pub fn new() -> Stream { Self::with_device(None) }
    /// A stream that binds its owning device before every HIP operation.
    pub fn new_on(device: i32) -> Stream { Self::with_device(Some(device)) }
    fn with_device(device: Option<i32>) -> Stream {
        if let Some(index) = device {
            if let Err(e) = bind_device(index) { panic!("{e}"); }
        }
        let mut s = null_mut();
        ck(unsafe { (api().hipStreamCreateWithFlags)(&mut s, 1) }, "hipStreamCreate");
        Stream(s, device, None)
    }
    /// This stream can launch the kernels of `code` through command lists, see lists.rs. `lists` switches between
    /// them and HIP. For a stream that one thread uses.
    pub fn with_lists(self, code: &'static [u8]) -> Stream {
        if !lists::wanted(code.as_ptr() == gpu().nemochonk().as_ptr()) || !gpu().chip.starts_with("gfx1100") { return self; }
        match Lane::new(&pci_of(self.1.unwrap_or(gpu().index)), code) {
            Ok(l) => Stream(self.0, self.1, Some(Box::leak(Box::new(l)))),
            Err(e) => { eprintln!("  No command lists: {e}"); self }
        }
    }
    pub fn lists(&self, on: bool) { if let Some(l) = self.2 { l.on.set(on); } }
    /// Before anything goes into HIP's queue: the lists are over.
    fn to_hip(&self) { if let Some(l) = self.2 { if l.busy.get() { l.finish(); } l.hip.set(true); } }
    fn bind(&self) {
        if let Some(device) = self.1 {
            if let Err(e) = bind_device(device) { panic!("{e}"); }
        }
    }
    pub fn sync(&self) { self.to_hip(); self.bind(); ck(unsafe { (api().hipStreamSynchronize)(self.0) }, "hipStreamSynchronize"); if let Some(l) = self.2 { l.hip.set(false); } }
    /// Records `e`; on Windows this is also what hands the queued work to the GPU.
    /// While lists are on it only hands them over: nobody waits for the events of a decode pass.
    pub fn record(&self, e: Event) {
        if let Some(l) = self.2.filter(|l| l.on.get()) { l.hand_over(); return; }
        self.to_hip();
        self.bind();
        // HIP 7.1 leaves re-recording a pending event undefined. Synchronizing a
        // newly created event returns immediately.
        #[cfg(any(target_os = "linux", feature = "as-linux"))]
        e.wait();
        ck(unsafe { (api().hipEventRecord)(e.0, self.0) }, "hipEventRecord");
    }
    /// Hands the queued work to the GPU, by recording an event nobody waits for: `e` on Windows. On Linux one of 32 markers, so that the
    /// wait in `record` is for the marker of 32 calls ago and not for the one just queued.
    pub fn hand_over(&self, e: Event) {
        if let Some(l) = self.2.filter(|l| l.on.get()) { l.flush(); return; }
        self.bind();
        #[cfg(not(any(target_os = "linux", feature = "as-linux")))]
        self.record(e);
        #[cfg(any(target_os = "linux", feature = "as-linux"))]
        {
            // One set of markers per device, created on that device by its first user: a marker
            // recorded on another device's stream is an invalid resource handle, which is what a
            // single shared set used to do the moment two devices shared one process.
            static MARKS: std::sync::Mutex<Vec<(i32, [Event; 32])>> = std::sync::Mutex::new(Vec::new());
            static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let _ = e;
            let dev = self.1.unwrap_or(-1);
            let i = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 32;
            let ev = {
                let mut marks = MARKS.lock().unwrap_or_else(|p| p.into_inner());
                if !marks.iter().any(|(d, _)| *d == dev) { marks.push((dev, std::array::from_fn(|_| Event::new_on(self.1)))); }
                marks.iter().find(|(d, _)| *d == dev).expect("just pushed").1[i]
            };
            self.record(ev);
        }
    }
    pub fn wait_event(&self, e: Event) { self.to_hip(); self.bind(); ck(unsafe { (api().hipStreamWaitEvent)(self.0, e.0, 0) }, "hipStreamWaitEvent"); }
    pub fn copy_h2d(&self, dst: Ptr, src: *const u8, n: usize) { self.to_hip(); self.bind(); ck(unsafe { (api().hipMemcpyAsync)(dst as H, src as H, n, 1, self.0) }, "copy to GPU"); }
    pub fn copy_d2h(&self, dst: *mut u8, src: Ptr, n: usize) { self.to_hip(); self.bind(); ck(unsafe { (api().hipMemcpyAsync)(dst as H, src as H, n, 2, self.0) }, "copy from GPU"); }
    pub fn copy_d2d(&self, dst: Ptr, src: Ptr, n: usize) { self.to_hip(); self.bind(); ck(unsafe { (api().hipMemcpyAsync)(dst as H, src as H, n, 3, self.0) }, "copy on GPU"); }
    pub fn zero(&self, dst: Ptr, n: usize) { self.fill(dst, 0, n); }
    pub fn fill(&self, dst: Ptr, byte: u8, n: usize) { self.to_hip(); self.bind(); ck(unsafe { (api().hipMemsetAsync)(dst as H, byte as i32, n, self.0) }, "hipMemset"); }

    /// Launches `groups` workgroups of `local` threads. `args` is a #[repr(C)] struct laid out like the kernel's parameters.
    pub fn launch<A: Copy>(&self, k: Kernel, groups: (u32, u32), local: u32, args: &A) {
        if groups.0 == 0 || groups.1 == 0 { return; }
        let mut size = std::mem::size_of::<A>();
        if let Some(l) = self.2 {
            if l.on.get() && l.takes(k.0, size) {
                if l.hip.get() { self.sync(); } // clears l.hip
                l.launch(k.0, groups, local, args as *const A as *const u8, size);
                return;
            }
            self.to_hip();
        }
        self.bind();
        // HIP_LAUNCH_PARAM_BUFFER_POINTER, ..._SIZE, END
        let mut extra: [*mut c_void; 5] = [1 as _, args as *const A as _, 2 as _, &mut size as *mut usize as _, 3 as _];
        ck(unsafe {
            (api().hipModuleLaunchKernel)(k.0, groups.0, groups.1, 1, local, 1, 1, 0, self.0, null_mut(), extra.as_mut_ptr())
        }, "kernel launch");
    }
}

pub struct Module(H, Option<i32>);
unsafe impl Send for Module {}
unsafe impl Sync for Module {}
impl Module {
    pub fn load(code: &[u8]) -> Result<Module, String> { Self::load_on(code, None) }
    /// Loads a module on an explicit device. The legacy path passes `None` and keeps its old behavior.
    pub fn load_on(code: &[u8], device: Option<i32>) -> Result<Module, String> {
        if let Some(index) = device { bind_device(index)?; }
        let mut m = null_mut();
        try_ck(unsafe { (api().hipModuleLoadData)(&mut m, code.as_ptr() as _) }, "hipModuleLoadData")?;
        Ok(Module(m, device))
    }
    pub fn get(&self, name: &str) -> Kernel {
        if let Some(index) = self.1 { if let Err(e) = bind_device(index) { panic!("{e}"); } }
        let mut f = null_mut();
        // A prompt's kernel may have a twin that gives the same numbers sooner (`gemm_ahead` in kernels/gemm.h). PYROCLAST_AHEAD=0 leaves it out.
        if name.starts_with("p_") && std::env::var("PYROCLAST_AHEAD").as_deref() != Ok("0") {
            let c = CString::new(format!("{name}_ahead")).unwrap();
            if unsafe { (api().hipModuleGetFunction)(&mut f, self.0, c.as_ptr()) } == 0 && !f.is_null() { lists::named(f, &format!("{name}_ahead")); return Kernel(f); }
            f = null_mut();
        }
        let c = CString::new(name).unwrap();
        ck(unsafe { (api().hipModuleGetFunction)(&mut f, self.0, c.as_ptr()) }, name);
        lists::named(f, name);
        Kernel(f)
    }
}

// ---------------------------------------------------------------- explicit devices
//
// The engine above intentionally keeps its original, single-device API. The types below are the opt-in
// distributed runtime: every handle records its owning device and binds that device before calling HIP.
// A pointer without a device is not accepted by the distributed copy and launch operations.

/// A device address and the HIP device that owns it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DevicePtr { pub device: i32, pub ptr: Ptr }

/// The HIP device currently bound to the calling thread.
pub fn current_device() -> Result<i32, String> {
    let mut index = -1;
    try_ck(unsafe { (api().hipGetDevice)(&mut index) }, "hipGetDevice")?;
    Ok(index)
}

/// An explicitly owned HIP device. This is independent of the process-wide `gpu()` selection.
#[derive(Clone)]
pub struct Device { gpu: Gpu }
impl Device {
    /// Opens a supported device by its HIP index and binds it to the calling thread.
    pub fn open(index: i32) -> Result<Device, String> {
        let gpu = Gpu::all().into_iter().find(|g| g.index == index)
            .ok_or_else(|| format!("HIP device {index} does not exist; visible devices: {:?}", Gpu::all().iter().map(|g| g.index).collect::<Vec<_>>()))?;
        if !gpu.supported() { return Err(format!("HIP device {index} ({}) has no kernels in this build", gpu.chip)); }
        try_ck(unsafe { (api().hipSetDevice)(index) }, "hipSetDevice")?;
        Ok(Device { gpu })
    }
    pub fn index(&self) -> i32 { self.gpu.index }
    pub fn gpu(&self) -> &Gpu { &self.gpu }
    /// Binds this device for the current thread. Every distributed operation calls this first.
    pub fn bind(&self) -> Result<(), String> { try_ck(unsafe { (api().hipSetDevice)(self.index()) }, "hipSetDevice") }
    pub fn mem_info(&self) -> Result<(usize, usize), String> {
        self.bind()?;
        let (mut free, mut total) = (0usize, 0usize);
        try_ck(unsafe { (api().hipMemGetInfo)(&mut free, &mut total) }, "hipMemGetInfo")?;
        Ok((free, total))
    }
    pub fn malloc(&self, n: usize) -> Result<DevicePtr, String> {
        self.bind()?;
        Ok(DevicePtr { device: self.index(), ptr: try_malloc(n)? })
    }
    pub fn free(&self, p: DevicePtr) -> Result<(), String> {
        if p.device != self.index() { return Err(format!("device {} cannot free a pointer owned by device {}", self.index(), p.device)); }
        self.bind()?;
        try_ck(unsafe { (api().hipFree)(p.ptr as H) }, "hipFree")
    }
    /// Page-locked host memory allocated while this device is bound.
    pub fn host_alloc(&self, n: usize, coherent: bool) -> Result<*mut u8, String> {
        self.bind()?;
        try_host_alloc(n, coherent)
    }
    pub fn host_free(&self, p: *mut u8) -> Result<(), String> {
        self.bind()?;
        try_ck(unsafe { (api().hipHostFree)(p as H) }, "hipHostFree")
    }
    pub fn stream(&self) -> Result<DeviceStream, String> { DeviceStream::new(self) }
    pub fn event(&self) -> Result<DeviceEvent, String> { DeviceEvent::new(self) }
    pub fn module(&self, code: &[u8]) -> Result<DeviceModule, String> { DeviceModule::load(self, code) }
    /// Whether this device can directly access `other`'s memory.
    pub fn can_access_peer(&self, other: &Device) -> Result<bool, String> {
        if self.index() == other.index() { return Ok(true); }
        self.bind()?;
        let mut can = 0;
        try_ck(unsafe { (api().hipDeviceCanAccessPeer)(&mut can, self.index(), other.index()) }, "hipDeviceCanAccessPeer")?;
        Ok(can != 0)
    }
    /// Enables direct access to `other` from this device. The caller must also enable the reverse direction if needed.
    pub fn enable_peer_access(&self, other: &Device) -> Result<(), String> {
        if self.index() == other.index() { return Ok(()); }
        self.bind()?;
        try_ck(unsafe { (api().hipDeviceEnablePeerAccess)(other.index(), 0) }, "hipDeviceEnablePeerAccess")
    }
}

/// An event owned by one HIP device.
#[derive(Clone, Copy)]
pub struct DeviceEvent { device: i32, raw: H }
unsafe impl Send for DeviceEvent {}
unsafe impl Sync for DeviceEvent {}
impl DeviceEvent {
    pub fn new(d: &Device) -> Result<DeviceEvent, String> {
        d.bind()?;
        let mut raw = null_mut();
        try_ck(unsafe { (api().hipEventCreateWithFlags)(&mut raw, 2) }, "hipEventCreate")?; // 2 = no timing
        Ok(DeviceEvent { device: d.index(), raw })
    }
    fn bind(&self) -> Result<(), String> { try_ck(unsafe { (api().hipSetDevice)(self.device) }, "hipSetDevice") }
    pub fn done(&self) -> Result<bool, String> {
        self.bind()?;
        let r = unsafe { (api().hipEventQuery)(self.raw) };
        if r == 0 { Ok(true) } else if r == 600 { Ok(false) } else { try_ck(r, "hipEventQuery")?; Ok(false) }
    }
    pub fn wait(&self) -> Result<(), String> {
        self.bind()?;
        try_ck(unsafe { (api().hipEventSynchronize)(self.raw) }, "hipEventSynchronize")
    }
    pub fn free(self) -> Result<(), String> {
        self.bind()?;
        try_ck(unsafe { (api().hipEventDestroy)(self.raw) }, "hipEventDestroy")
    }
}

/// A stream owned by one HIP device. Copies and launches check the pointer's device before submitting work.
#[derive(Clone, Copy)]
pub struct DeviceStream { device: i32, raw: H }
unsafe impl Send for DeviceStream {}
unsafe impl Sync for DeviceStream {}
impl DeviceStream {
    pub fn new(d: &Device) -> Result<DeviceStream, String> {
        d.bind()?;
        let mut raw = null_mut();
        try_ck(unsafe { (api().hipStreamCreateWithFlags)(&mut raw, 1) }, "hipStreamCreate")?;
        Ok(DeviceStream { device: d.index(), raw })
    }
    pub fn device(&self) -> i32 { self.device }
    fn bind(&self) -> Result<(), String> { try_ck(unsafe { (api().hipSetDevice)(self.device) }, "hipSetDevice") }
    fn owns(&self, p: DevicePtr) -> Result<(), String> {
        if p.device == self.device { Ok(()) } else { Err(format!("stream on device {} cannot use a pointer owned by device {}", self.device, p.device)) }
    }
    pub fn sync(&self) -> Result<(), String> {
        self.bind()?;
        try_ck(unsafe { (api().hipStreamSynchronize)(self.raw) }, "hipStreamSynchronize")
    }
    pub fn device_sync(&self) -> Result<(), String> {
        self.bind()?;
        try_ck(unsafe { (api().hipDeviceSynchronize)() }, "hipDeviceSynchronize")
    }
    pub fn record(&self, e: DeviceEvent) -> Result<(), String> {
        if e.device != self.device { return Err(format!("cannot record a device {} event on a device {} stream", e.device, self.device)); }
        self.bind()?;
        // Re-recording a pending event is undefined in HIP 7.1. A newly created
        // event synchronizes immediately, just as it does for the legacy API.
        #[cfg(any(target_os = "linux", feature = "as-linux"))]
        e.wait()?;
        try_ck(unsafe { (api().hipEventRecord)(e.raw, self.raw) }, "hipEventRecord")
    }
    pub fn wait_event(&self, e: DeviceEvent) -> Result<(), String> {
        if e.device != self.device { return Err(format!("cannot wait for a device {} event on a device {} stream", e.device, self.device)); }
        self.bind()?;
        try_ck(unsafe { (api().hipStreamWaitEvent)(self.raw, e.raw, 0) }, "hipStreamWaitEvent")
    }
    pub fn copy_h2d(&self, dst: DevicePtr, src: *const u8, n: usize) -> Result<(), String> {
        self.owns(dst)?;
        self.bind()?;
        try_ck(unsafe { (api().hipMemcpyAsync)(dst.ptr as H, src as H, n, 1, self.raw) }, "copy to GPU")
    }
    pub fn copy_d2h(&self, dst: *mut u8, src: DevicePtr, n: usize) -> Result<(), String> {
        self.owns(src)?;
        self.bind()?;
        try_ck(unsafe { (api().hipMemcpyAsync)(dst as H, src.ptr as H, n, 2, self.raw) }, "copy from GPU")
    }
    pub fn copy_d2d(&self, dst: DevicePtr, src: DevicePtr, n: usize) -> Result<(), String> {
        self.owns(dst)?;
        self.owns(src)?;
        self.bind()?;
        try_ck(unsafe { (api().hipMemcpyAsync)(dst.ptr as H, src.ptr as H, n, 3, self.raw) }, "copy on GPU")
    }
    /// Copies between devices. The stream must belong to the destination device; the source must already be ordered
    /// (use `copy_peer_ordered`, or synchronize/record an event on the source stream before calling this).
    pub fn copy_peer(&self, dst: DevicePtr, src: DevicePtr, n: usize) -> Result<(), String> {
        if dst.device == src.device { return self.copy_d2d(dst, src, n); }
        if dst.device != self.device { return Err(format!("peer copy destination device {} does not match stream device {}", dst.device, self.device)); }
        self.bind()?;
        try_ck(unsafe { (api().hipMemcpyPeerAsync)(dst.ptr as H, dst.device, src.ptr as H, src.device, n, self.raw) }, "peer copy to GPU")
    }
    /// Synchronizes the source stream before starting an asynchronous peer copy on the destination stream.
    pub fn copy_peer_ordered(&self, source: &DeviceStream, dst: DevicePtr, src: DevicePtr, n: usize) -> Result<(), String> {
        if source.device != src.device { return Err(format!("source stream device {} does not own source pointer device {}", source.device, src.device)); }
        source.sync()?;
        self.copy_peer(dst, src, n)
    }
    pub fn zero(&self, dst: DevicePtr, n: usize) -> Result<(), String> {
        self.owns(dst)?;
        self.bind()?;
        try_ck(unsafe { (api().hipMemsetAsync)(dst.ptr as H, 0, n, self.raw) }, "hipMemset")
    }
    /// Launches `groups` workgroups of `local` threads on the kernel's owning device.
    pub fn launch<A: Copy>(&self, k: DeviceKernel, groups: (u32, u32), local: u32, args: &A) -> Result<(), String> {
        if k.device != self.device { return Err(format!("cannot launch a device {} kernel on a device {} stream", k.device, self.device)); }
        if groups.0 == 0 || groups.1 == 0 { return Ok(()); }
        self.bind()?;
        let mut size = std::mem::size_of::<A>();
        // HIP_LAUNCH_PARAM_BUFFER_POINTER, ..._SIZE, END
        let mut extra: [*mut c_void; 5] = [1 as _, args as *const A as _, 2 as _, &mut size as *mut usize as _, 3 as _];
        try_ck(unsafe { (api().hipModuleLaunchKernel)(k.raw, groups.0, groups.1, 1, local, 1, 1, 0, self.raw, null_mut(), extra.as_mut_ptr()) }, "kernel launch")
    }
    pub fn free(self) -> Result<(), String> {
        self.bind()?;
        try_ck(unsafe { (api().hipStreamDestroy)(self.raw) }, "hipStreamDestroy")
    }
}

/// A module loaded on one HIP device.
pub struct DeviceModule { device: i32, raw: H }
unsafe impl Send for DeviceModule {}
unsafe impl Sync for DeviceModule {}
impl DeviceModule {
    pub fn load(d: &Device, code: &[u8]) -> Result<DeviceModule, String> {
        d.bind()?;
        let mut raw = null_mut();
        try_ck(unsafe { (api().hipModuleLoadData)(&mut raw, code.as_ptr() as _) }, "hipModuleLoadData")?;
        Ok(DeviceModule { device: d.index(), raw })
    }
    pub fn get(&self, name: &str) -> Result<DeviceKernel, String> {
        try_ck(unsafe { (api().hipSetDevice)(self.device) }, "hipSetDevice")?;
        let c = CString::new(name).unwrap();
        let mut raw = null_mut();
        try_ck(unsafe { (api().hipModuleGetFunction)(&mut raw, self.raw, c.as_ptr()) }, name)?;
        Ok(DeviceKernel { device: self.device, raw })
    }
    pub fn free(self) -> Result<(), String> {
        try_ck(unsafe { (api().hipSetDevice)(self.device) }, "hipSetDevice")?;
        try_ck(unsafe { (api().hipModuleUnload)(self.raw) }, "hipModuleUnload")
    }
}

/// A kernel function owned by one HIP device.
#[derive(Clone, Copy)]
pub struct DeviceKernel { device: i32, raw: H }
unsafe impl Send for DeviceKernel {}
unsafe impl Sync for DeviceKernel {}

#[cfg(test)]
mod tests {
    use super::*;
    fn g(index: i32, chip: &str, gib: usize, integrated: bool) -> Gpu { Gpu { index, siblings: 1, name: format!("card {index}"), chip: chip.into(), total: gib << 30, integrated, luid: 0, pci: String::new() } }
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
