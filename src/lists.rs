// Command lists for decode on RDNA 3 and Linux (PYROCLAST_LISTS=0 goes without them).
//
// A HIP launch is an AQL packet of its own. Between two of them the GPU's command processor needs about 3 us, of which 1.5 us are the
// packet's own. Here the launches of a pass are written as PM4 commands into lists, and a queue of our own gets one packet per list. After
// each launch a list waits for the end of its waves and drops the L0, L1 and scalar caches, so the next one sees all it wrote (measured:
// without that it does not). The same kernels run with the same arguments.
//
// The rules that `hip::Stream` keeps: HIP's queue is empty when the first list goes out, and the lists are over before HIP gets more work.
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr::null_mut;
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicU32, Ordering::Release};

type H = *mut c_void;
type Handle = u64; // HSA's agents, pools, signals and symbols are structs of one u64

/// PYROCLAST_LISTS: 0 = never, 1 = every model. Without it only the kernels they were measured with (`usual`), NemoChonk's.
pub fn wanted(usual: bool) -> bool {
    static SAID: OnceLock<Option<bool>> = OnceLock::new();
    let said = *SAID.get_or_init(|| match std::env::var("PYROCLAST_LISTS").as_deref() { Ok("0") => Some(false), Ok("1") => Some(true), _ => None });
    cfg!(target_os = "linux") && said.unwrap_or(usual)
}

/// HIP's handles of the kernels fetched so far, with their names.
static NAMES: Mutex<Vec<(usize, String)>> = Mutex::new(Vec::new());
pub fn named(k: H, name: &str) { if wanted(true) { NAMES.lock().unwrap().push((k as usize, name.into())); } }

#[cfg(target_os = "linux")]
extern "C" { fn dlopen(filename: *const c_char, flags: i32) -> H; fn dlsym(handle: H, symbol: *const c_char) -> H; }
#[cfg(not(target_os = "linux"))]
unsafe fn dlopen(_: *const c_char, _: i32) -> H { null_mut() }
#[cfg(not(target_os = "linux"))]
unsafe fn dlsym(_: H, _: *const c_char) -> H { null_mut() }

macro_rules! hsa {
    ($($name:ident: fn($($t:ty),*) $(-> $r:ty)?;)*) => {
        #[allow(non_snake_case)]
        struct Hsa { $($name: unsafe extern "C" fn($($t),*) $(-> $r)?,)* }
        impl Hsa {
            unsafe fn load(m: H) -> Result<Hsa, String> {
                Ok(Hsa { $($name: {
                    let p = dlsym(m, concat!(stringify!($name), "\0").as_ptr() as _);
                    if p.is_null() { return Err(concat!("libhsa-runtime64.so has no ", stringify!($name)).into()); }
                    std::mem::transmute::<H, unsafe extern "C" fn($($t),*) $(-> $r)?>(p)
                },)* })
            }
        }
    };
}
type Each = unsafe extern "C" fn(Handle, H) -> i32;
hsa! {
    hsa_init: fn() -> i32;
    hsa_status_string: fn(i32, *mut *const c_char) -> i32;
    hsa_iterate_agents: fn(Each, H) -> i32;
    hsa_agent_get_info: fn(Handle, u32, H) -> i32;
    hsa_amd_agent_iterate_memory_pools: fn(Handle, Each, H) -> i32;
    hsa_amd_memory_pool_get_info: fn(Handle, u32, H) -> i32;
    hsa_amd_memory_pool_allocate: fn(Handle, usize, u32, *mut H) -> i32;
    hsa_amd_agents_allow_access: fn(u32, *const Handle, *const u32, *const c_void) -> i32;
    hsa_code_object_reader_create_from_memory: fn(*const c_void, usize, *mut Handle) -> i32;
    hsa_executable_create_alt: fn(u32, u32, *const c_char, *mut Handle) -> i32;
    hsa_executable_load_agent_code_object: fn(Handle, Handle, Handle, *const c_char, H) -> i32;
    hsa_executable_freeze: fn(Handle, *const c_char) -> i32;
    hsa_executable_get_symbol_by_name: fn(Handle, *const c_char, *const Handle, *mut Handle) -> i32;
    hsa_executable_symbol_get_info: fn(Handle, u32, H) -> i32;
    hsa_queue_create: fn(Handle, u32, u32, Option<unsafe extern "C" fn(i32, *mut Queue, H)>, H, u32, u32, *mut *mut Queue) -> i32;
    hsa_queue_add_write_index_relaxed: fn(*const Queue, u64) -> u64;
    hsa_queue_load_read_index_scacquire: fn(*const Queue) -> u64;
    hsa_signal_create: fn(i64, u32, *const Handle, *mut Handle) -> i32;
    hsa_signal_store_relaxed: fn(Handle, i64);
    hsa_signal_store_screlease: fn(Handle, i64);
    hsa_signal_wait_scacquire: fn(Handle, u32, i64, u64, u32) -> i64;
}
#[repr(C)] struct Queue { kind: u32, features: u32, base: *mut u32, doorbell: Handle, size: u32, reserved: u32, id: u64 }

fn hsa() -> Result<&'static Hsa, String> {
    static API: OnceLock<Result<Hsa, String>> = OnceLock::new();
    API.get_or_init(|| unsafe {
        // RTLD_NOW | RTLD_NOLOAD: the runtime HIP itself uses, never a second one
        let m = dlopen(c"libhsa-runtime64.so.1".as_ptr(), 2 | 4);
        if m.is_null() { return Err("HIP has not loaded libhsa-runtime64.so.1".into()); }
        let a = Hsa::load(m)?;
        let r = (a.hsa_init)();
        if r != 0 { return Err(format!("hsa_init: {r}")); }
        Ok(a)
    }).as_ref().map_err(|e| e.clone())
}
fn ck(r: i32, what: &str) -> Result<(), String> {
    if r == 0 || r == 1 { return Ok(()); } // 1: an iteration ended early
    let mut s = std::ptr::null();
    unsafe { (hsa()?.hsa_status_string)(r, &mut s); }
    Err(format!("{what}: {}", if s.is_null() { format!("{r}") } else { unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned() }))
}
unsafe extern "C" fn queue_error(r: i32, _: *mut Queue, _: H) {
    let mut s = std::ptr::null();
    if let Ok(a) = hsa() { (a.hsa_status_string)(r, &mut s); }
    eprintln!("The queue of command lists failed: {} ({r}). PYROCLAST_LISTS=0 goes without them.", if s.is_null() { "?".into() } else { CStr::from_ptr(s).to_string_lossy() });
    std::process::abort();
}

/// COMPUTE_PGM_RSRC1.PRIV. The command processor sets it for AQL packets; a launch written by hand has to. Without it an RDNA 3 card can fault
/// when the driver interrupts the queue and later restores its waves (CWSR).
const PRIV: u32 = 1 << 20;
#[derive(Clone, Copy)]
struct Info { object: u64, code: u64, r1: u32, r2: u32, r3: u32, wave32: u32, group: u32, private: u32, args: u32 }

const PARTS: usize = 16;          // the rings are used in parts, and a part again when all in it is over
const WORDS: usize = 64 << 10;    // commands per part
const ARGS: usize = 512 << 10;    // bytes of arguments per part
const MOST: usize = 64;           // words of one launch at most
/// After so many launches since the GPU ran dry a list goes out: at first soon, so that the GPU has work while the rest is written.
fn due(n: usize) -> bool { matches!(n, 3 | 10 | 24 | 48) || n % 48 == 0 }

pub struct Lane {
    q: *mut Queue, gpu: Handle, exe: Handle,
    kernels: RefCell<HashMap<usize, Option<Info>>>,
    words: *mut u32, args: *mut u8,
    part: Cell<usize>, at: Cell<usize>, from: Cell<usize>, arg: Cell<usize>, // the part in use, its next word, where the open list begins, its next argument
    over: [Handle; PARTS + 1], // signals: 0 when a part (the last: everything) is over
    launched: Cell<usize>,
    pub on: Cell<bool>,
    pub busy: Cell<bool>, // the lists may still run
    pub hip: Cell<bool>,  // HIP's queue may still run
}

struct Find { a: &'static Hsa, bdf: u32, domain: u32, gpu: Handle, cpu: Handle }
unsafe extern "C" fn agent(h: Handle, to: H) -> i32 {
    let f = &mut *(to as *mut Find);
    let (mut kind, mut bdf, mut domain) = (9u32, 0u32, 0u32);
    (f.a.hsa_agent_get_info)(h, 17, &mut kind as *mut _ as H);
    if kind == 0 { if f.cpu == 0 { f.cpu = h; } return 0; }
    (f.a.hsa_agent_get_info)(h, 0xA006, &mut bdf as *mut _ as H);
    (f.a.hsa_agent_get_info)(h, 0xA00F, &mut domain as *mut _ as H);
    if kind == 1 && bdf == f.bdf && domain == f.domain { f.gpu = h; }
    0
}
unsafe extern "C" fn pool(h: Handle, to: H) -> i32 {
    let f = &mut *(to as *mut (&'static Hsa, Handle));
    let (mut seg, mut flags) = (9u32, 0u32);
    (f.0.hsa_amd_memory_pool_get_info)(h, 0, &mut seg as *mut _ as H);
    if seg == 0 { (f.0.hsa_amd_memory_pool_get_info)(h, 1, &mut flags as *mut _ as H); if flags & 1 != 0 && f.1 == 0 { f.1 = h; } }
    0
}

impl Lane {
    /// `pci`: the card's address as HIP writes it, `code`: the code object whose kernels the lists will launch.
    pub fn new(pci: &str, code: &'static [u8]) -> Result<Lane, String> {
        let a = hsa()?;
        let n: Vec<u32> = pci.split([':', '.']).map(|x| u32::from_str_radix(x, 16).unwrap_or(0)).collect();
        if n.len() < 3 { return Err(format!("PCI address {pci}")); }
        unsafe {
            let mut f = Find { a, bdf: n[1] << 8 | n[2] << 3 | n.get(3).copied().unwrap_or(0), domain: n[0], gpu: 0, cpu: 0 };
            ck((a.hsa_iterate_agents)(agent, &mut f as *mut _ as H), "hsa_iterate_agents")?;
            if f.gpu == 0 || f.cpu == 0 { return Err(format!("HSA does not know the card at {pci}")); }
            let mut po = (a, 0);
            ck((a.hsa_amd_agent_iterate_memory_pools)(f.cpu, pool, &mut po as *mut _ as H), "memory pools")?;
            let alloc = |n: usize, flags: u32| -> Result<H, String> {
                let mut p = null_mut();
                ck((a.hsa_amd_memory_pool_allocate)(po.1, n, flags, &mut p), "memory for command lists")?;
                ck((a.hsa_amd_agents_allow_access)(1, &f.gpu, std::ptr::null(), p), "access to command lists")?;
                Ok(p)
            };
            let (words, args) = (alloc(PARTS * WORDS * 4, 4)? as *mut u32, alloc(PARTS * ARGS, 0)? as *mut u8); // 4: executable
            let (mut reader, mut exe) = (0, 0);
            ck((a.hsa_code_object_reader_create_from_memory)(code.as_ptr() as _, code.len(), &mut reader), "code object")?;
            ck((a.hsa_executable_create_alt)(1, 0, std::ptr::null(), &mut exe), "executable")?;
            ck((a.hsa_executable_load_agent_code_object)(exe, f.gpu, reader, std::ptr::null(), null_mut()), "loading the kernels")?;
            ck((a.hsa_executable_freeze)(exe, std::ptr::null()), "freezing the kernels")?;
            let mut q = null_mut();
            ck((a.hsa_queue_create)(f.gpu, 4096, 1, Some(queue_error), null_mut(), u32::MAX, u32::MAX, &mut q), "queue")?;
            let mut over = [0; PARTS + 1];
            for s in &mut over { ck((a.hsa_signal_create)(0, 0, std::ptr::null(), s), "signal")?; }
            Ok(Lane { q, gpu: f.gpu, exe, kernels: RefCell::default(), words, args, part: Cell::new(0), at: Cell::new(0), from: Cell::new(0), arg: Cell::new(0), over, launched: Cell::new(0), on: Cell::new(false), busy: Cell::new(false), hip: Cell::new(true) })
        }
    }
    fn api(&self) -> &'static Hsa { hsa().expect("loaded in new") }
    fn info(&self, k: H) -> Option<Info> {
        *self.kernels.borrow_mut().entry(k as usize).or_insert_with(|| {
            let name = NAMES.lock().unwrap().iter().find(|n| n.0 == k as usize)?.1.clone();
            let a = self.api();
            unsafe {
                let mut s = 0;
                if (a.hsa_executable_get_symbol_by_name)(self.exe, CString::new(format!("{name}.kd")).unwrap().as_ptr(), &self.gpu, &mut s) != 0 { return None; }
                let get = |what: u32| { let mut v = 0u32; (a.hsa_executable_symbol_get_info)(s, what, &mut v as *mut _ as H); v };
                let mut object = 0u64;
                (a.hsa_executable_symbol_get_info)(s, 22, &mut object as *mut _ as H);
                // The kernel descriptor (AMDGPU user guide, code object v3 and later).
                let at = |o: u64| ((object + o) as *const u32).read_unaligned();
                let (group, private, args) = (get(13), get(14), get(11));
                let props = at(56) & 0xffff;
                if object == 0 || props & 0x7f != 8 { return None; } // more in its registers at the start than the arguments' address
                let entry = ((object + 16) as *const i64).read_unaligned();
                Some(Info { object, code: object.wrapping_add_signed(entry) >> 8, r1: at(48) | PRIV, r2: at(52) | group.div_ceil(512) << 15, r3: at(44), wave32: props >> 10 & 1, group, private, args })
            }
        })
    }
    /// Whether the lists can launch `k` with so many bytes of arguments.
    pub fn takes(&self, k: H, bytes: usize) -> bool { self.info(k).is_some_and(|i| i.args as usize <= bytes.next_multiple_of(8) && bytes <= 4096) }

    fn push(&self, packet: &[u32; 16]) {
        let a = self.api();
        unsafe {
            let q = &*self.q;
            let w = (a.hsa_queue_add_write_index_relaxed)(q, 1);
            while w - (a.hsa_queue_load_read_index_scacquire)(q) >= q.size as u64 { std::hint::spin_loop(); }
            let d = q.base.add((w % q.size as u64) as usize * 16);
            for i in 1..16 { d.add(i).write_volatile(packet[i]); }
            (*(d as *const AtomicU32)).store(packet[0], Release); // the header last: it makes the packet valid
            (a.hsa_signal_store_screlease)(q.doorbell, w as i64);
        }
    }
    /// A signal for when everything so far is over.
    fn mark(&self, i: usize) {
        unsafe { (self.api().hsa_signal_store_relaxed)(self.over[i], 1); }
        let mut p = [0u32; 16];
        p[0] = 3 | 1 << 8 | 2 << 9 | 2 << 11; // barrier-AND, after all before it, system scope
        (p[14], p[15]) = (self.over[i] as u32, (self.over[i] >> 32) as u32);
        self.push(&p);
    }
    fn wait(&self, i: usize) { while unsafe { (self.api().hsa_signal_wait_scacquire)(self.over[i], 2, 1, u64::MAX, 1) } > 0 {} } // 2: less than, 1: spinning
    /// Hands the open list to the GPU.
    pub fn flush(&self) {
        let (from, at) = (self.from.get(), self.at.get());
        if from == at { return; }
        let a = unsafe { self.words.add(self.part.get() * WORDS + from) } as u64;
        let mut p = [0u32; 16];
        p[0] = 1 << 8 | 1 << 9 | 1 << 11 | 1 << 16; // vendor packet 1: a list of PM4 commands
        (p[1], p[2], p[3], p[4], p[5]) = (3 << 30 | 2 << 16 | 0x3F << 8, a as u32, (a >> 32) as u32, (at - from) as u32 | 1 << 23, 10);
        self.push(&p);
        self.from.set(at);
    }
    pub fn launch(&self, k: H, groups: (u32, u32), local: u32, args: *const u8, bytes: usize) {
        let i = self.info(k).expect("asked before");
        if self.at.get() + MOST > WORDS || self.arg.get() + bytes + 64 > ARGS {
            self.flush();
            self.mark(self.part.get());
            self.part.set((self.part.get() + 1) % PARTS);
            self.wait(self.part.get());
            self.at.set(0); self.from.set(0); self.arg.set(0);
        }
        let to = unsafe { self.args.add(self.part.get() * ARGS + self.arg.get()) };
        unsafe { std::ptr::copy_nonoverlapping(args, to, bytes); }
        self.arg.set((self.arg.get() + bytes).next_multiple_of(64));
        let ka = to as u64;
        self.busy.set(true);
        self.launched.set(self.launched.get() + 1);
        if i.private > 0 {
            // the runtime gives its own packets their scratch memory
            self.flush();
            let mut p = [0u32; 16];
            p[0] = 2 | 1 << 8 | 1 << 9 | 1 << 11 | 2 << 16;
            (p[1], p[2], p[3], p[4], p[5]) = (local | 1 << 16, 1, groups.0 * local, groups.1, 1);
            (p[6], p[7], p[8], p[9], p[10], p[11]) = (i.private, i.group, i.object as u32, (i.object >> 32) as u32, ka as u32, (ka >> 32) as u32);
            self.push(&p);
            return;
        }
        let base = unsafe { self.words.add(self.part.get() * WORDS) };
        let mut at = self.at.get();
        let mut put = |v: &[u32]| for &x in v { unsafe { base.add(at).write_volatile(x); } at += 1; };
        let sh = |reg: u32, n: u32| [3 << 30 | n << 16 | 0x76 << 8, reg - 0x2C00]; // SET_SH_REG of n registers
        // ACQUIRE_MEM: drop the scalar cache (7), L0 (8) and L1 (9)
        let acquire = [3 << 30 | 6 << 16 | 0x58 << 8, 0, u32::MAX, 0xffffff, 0, 0, 10, 1 << 7 | 1 << 8 | 1 << 9];
        put(&acquire);
        put(&sh(0x2E0C, 2)); put(&[i.code as u32, (i.code >> 32) as u32]); // COMPUTE_PGM_LO, HI
        put(&sh(0x2E12, 2)); put(&[i.r1, i.r2]);
        put(&sh(0x2E28, 1)); put(&[i.r3]);
        // COMPUTE_TMPRING_SIZE stays as it is: the runtime sets it once per queue, and a kernel with scratch memory hangs without it.
        put(&sh(0x2E15, 1)); put(&[0]); // COMPUTE_RESOURCE_LIMITS
        put(&sh(0x2E40, 2)); put(&[ka as u32, (ka >> 32) as u32]); // COMPUTE_USER_DATA_0, 1
        put(&sh(0x2E04, 6)); put(&[0, 0, 0, local, 1, 1]); // COMPUTE_START_X.., NUM_THREAD_X..
        put(&[3 << 30 | 3 << 16 | 0x15 << 8, groups.0, groups.1, 1, 1 | 1 << 2 | i.wave32 << 15]); // DISPATCH_DIRECT
        put(&[3 << 30 | 0x46 << 8, 7 | 4 << 8]); // EVENT_WRITE: CS_PARTIAL_FLUSH, wait for the waves
        self.at.set(at);
        if due(self.launched.get()) { self.flush(); }
    }
    /// Waits until all lists are over.
    pub fn finish(&self) {
        self.flush();
        self.mark(PARTS);
        self.wait(PARTS);
        self.busy.set(false);
        self.launched.set(0);
    }
    /// The owner is done queueing for now: the next launches go out soon again.
    pub fn hand_over(&self) { self.flush(); self.launched.set(0); }
}
