// What the graphics card and the processor are doing, from AMD's driver library and Windows' counters, or from the files of the amdgpu driver. It only reads.
use super::pc::Card;
use std::time::{Duration, Instant, SystemTime};

/// Clock in MHz, power in W, `hot` in degrees; `load`, `memory` (how busy the card's memory is), `cpu` and `own_cpu` in percent; `most`: GB/s that memory can do. `own`: bytes that the engine has on the card and
/// in RAM as graphics memory. `files`: GB/s that it reads from its files and writes to them; Windows counts what comes from its own cache too.
#[derive(Clone, Default, Debug)]
pub struct Now { pub load: Option<u32>, pub memory: Option<u32>, pub most: Option<u32>, pub clock: Option<u32>, pub power: Option<u32>, pub hot: Option<u32>, pub cpu: Option<f64>, pub own_cpu: Option<f64>, pub own: Option<(f64, f64)>, pub files: Option<[f64; 2]> }

/// Processor times so far: busy and all, of the whole PC; and of one process.
#[derive(Clone, Copy, Default)]
struct Times { busy: u64, all: u64, pid: u32, own: u64 }

/// Bytes read and written by a process so far, and when that was looked up.
type Moved = (u32, [u64; 2], Instant);

pub struct Sensors { card: imp::Gpu, before: Times, moved: Option<Moved> }
impl Sensors {
    pub fn new(card: Option<&Card>) -> Sensors { Sensors { card: imp::Gpu::new(card), before: Times::default(), moved: None } }
    /// `pid`: the engine, if there is one.
    pub fn read(&mut self, pid: Option<u32>) -> Now {
        let mut n = self.card.read(pid);
        let b = self.before;
        if let Some((busy, all)) = imp::cpu() {
            let own = pid.and_then(imp::used);
            let t = Times { busy, all, pid: if own.is_some() { pid.unwrap_or(0) } else { 0 }, own: own.unwrap_or(0) };
            let share = |x: u64| 100.0 * x as f64 / all.saturating_sub(b.all).max(1) as f64;
            if b.all > 0 && all > b.all {
                n.cpu = Some(share(busy.saturating_sub(b.busy)).min(100.0));
                if t.pid != 0 && t.pid == b.pid { n.own_cpu = Some(share(t.own.saturating_sub(b.own)).min(100.0)); }
            }
            self.before = t;
        }
        let now = pid.and_then(|p| Some((p, imp::moved(p)?, Instant::now())));
        if let (Some((p, a, from)), Some((q, b, to))) = (self.moved, now) {
            let seconds = (to - from).as_secs_f64();
            if p == q && seconds > 0.0 { n.files = Some([0, 1].map(|i| b[i].saturating_sub(a[i]) as f64 / seconds / 1e9)); }
        }
        self.moved = now;
        n
    }
}
pub use imp::{listener, started};

#[cfg(windows)]
mod imp {
    use super::*;
    use std::ffi::{c_char, c_void};
    type H = *mut c_void;
    type Pdh = *mut u8; // as in win.rs
    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryExW(name: *const u16, file: H, flags: u32) -> H;
        fn GetProcAddress(m: H, name: *const c_char) -> H;
        fn GetSystemTimes(idle: *mut u64, kernel: *mut u64, user: *mut u64) -> i32;
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> H;
        fn GetProcessTimes(p: H, created: *mut u64, ended: *mut u64, kernel: *mut u64, user: *mut u64) -> i32;
        fn GetProcessIoCounters(p: H, to: *mut [u64; 6]) -> i32;
        fn CloseHandle(h: H) -> i32;
    }
    #[link(name = "iphlpapi")]
    extern "system" { fn GetExtendedTcpTable(to: *mut u32, size: *mut u32, order: i32, family: u32, class: i32, zero: u32) -> u32; }
    #[link(name = "pdh")]
    extern "system" {
        fn PdhOpenQueryW(src: *const u16, user: usize, q: *mut Pdh) -> u32;
        fn PdhAddEnglishCounterW(q: Pdh, path: *const u16, user: usize, c: *mut Pdh) -> u32;
        fn PdhCollectQueryData(q: Pdh) -> u32;
        fn PdhGetFormattedCounterArrayW(c: Pdh, fmt: u32, size: *mut u32, n: *mut u32, items: *mut Item) -> u32;
        fn PdhCloseQuery(q: Pdh) -> u32;
    }
    #[repr(C)]
    struct Item { name: *mut u16, status: u32, value: i64 }
    type Query = unsafe extern "system" fn(H, i32, *mut [i32; 513]) -> i32;
    type Count = unsafe extern "system" fn(H, *mut i32) -> i32;
    type Memory = unsafe extern "system" fn(H, i32, *mut [u64; 37]) -> i32; // ADLMemoryInfo2: the size in bytes, 256 bytes for its kind, MB/s, and 24 bytes more

    /// AMD's driver library (ADL): its context, how to ask it, the number it has for the card, and the GB/s of the card's memory.
    pub struct Gpu(Option<(H, Query, i32, Option<u32>)>);
    /// The first of those with the most memory, as pc::card chooses too. Graphics inside a processor are often listed first.
    pub(super) fn largest(sizes: impl Iterator<Item = Option<u64>>) -> i32 { sizes.enumerate().filter_map(|(i, n)| Some((n?, i))).fold((0, 0), |a, x| if x.0 > a.0 { x } else { a }).1 as i32 }
    /// ADL asks for memory once and never gives it back.
    unsafe extern "system" fn room(n: i32) -> H { Box::leak(vec![0u64; n.max(0) as usize / 8 + 1].into_boxed_slice()).as_mut_ptr() as H }
    impl Gpu {
        pub fn new(_: Option<&Card>) -> Gpu {
            type Create = unsafe extern "system" fn(unsafe extern "system" fn(i32) -> H, i32, *mut H) -> i32;
            unsafe {
                let name: Vec<u16> = "atiadlxx.dll\0".encode_utf16().collect();
                let m = LoadLibraryExW(name.as_ptr(), std::ptr::null_mut(), 0x800); // from System32 only
                if m.is_null() { return Gpu(None); }
                let (create, query) = (GetProcAddress(m, c"ADL2_Main_Control_Create".as_ptr()), GetProcAddress(m, c"ADL2_New_QueryPMLogData_Get".as_ptr()));
                if create.is_null() || query.is_null() { return Gpu(None); }
                let mut ctx = std::ptr::null_mut();
                if std::mem::transmute::<H, Create>(create)(room, 1, &mut ctx) != 0 { return Gpu(None); }
                let (count, memory) = (GetProcAddress(m, c"ADL2_Adapter_NumberOfAdapters_Get".as_ptr()), GetProcAddress(m, c"ADL2_Adapter_MemoryInfo2_Get".as_ptr()));
                let mut n = 0;
                let known = !count.is_null() && !memory.is_null() && std::mem::transmute::<H, Count>(count)(ctx, &mut n) == 0;
                let of = |i: i32| { let mut b = [0u64; 37]; (known && std::mem::transmute::<H, Memory>(memory)(ctx, i, &mut b) == 0).then_some(b) };
                let at = largest((0..if known { n } else { 0 }).map(|i| of(i).map(|b| b[0])));
                let most = of(at).map(|b| (b[33] / 1000) as u32).filter(|m| (10..100_000).contains(m));
                Gpu(Some((ctx, std::mem::transmute::<H, Query>(query), at, most)))
            }
        }
        pub fn read(&self, pid: Option<u32>) -> Now {
            let mut n = Now { own: pid.and_then(memory), ..Now::default() };
            let Some((ctx, query, at, most)) = self.0 else { return n };
            let mut log = [0i32; 513]; // ADLPMLogDataOutput: its size, then for each of 256 sensors whether there is one and what it says
            log[0] = 4 * 513;
            if unsafe { query(ctx, at, &mut log) } != 0 { return n; }
            let get = |i: usize| (log[1 + 2 * i] != 0).then_some(log[2 + 2 * i].max(0) as u32);
            (n.clock, n.load, n.memory, n.most, n.hot, n.power) = (get(1), get(19), get(20), most, get(27), get(73).or(get(23)));
            n
        }
    }
    /// What Windows counts for one process: graphics memory on the card, and in RAM.
    fn memory(pid: u32) -> Option<(f64, f64)> {
        let start = format!("pid_{pid}_");
        unsafe {
            let mut q = std::ptr::null_mut();
            if PdhOpenQueryW(std::ptr::null(), 0, &mut q) != 0 { return None; }
            let counters = ["\\GPU Process Memory(*)\\Dedicated Usage\0", "\\GPU Process Memory(*)\\Shared Usage\0"].map(|p| { let mut c = std::ptr::null_mut(); PdhAddEnglishCounterW(q, p.encode_utf16().collect::<Vec<_>>().as_ptr(), 0, &mut c); c });
            PdhCollectQueryData(q);
            let sum = |c: Pdh| {
                let (mut size, mut n) = (0u32, 0u32);
                PdhGetFormattedCounterArrayW(c, 0x400, &mut size, &mut n, std::ptr::null_mut()); // 0x400: 64-bit integers
                let mut b = vec![0u64; size as usize / 8 + 1];
                if size == 0 || PdhGetFormattedCounterArrayW(c, 0x400, &mut size, &mut n, b.as_mut_ptr() as *mut Item) != 0 { return None; }
                let name = |p: *const u16| String::from_utf16_lossy(std::slice::from_raw_parts(p, (0..200).take_while(|&i| *p.add(i) != 0).count()));
                Some(std::slice::from_raw_parts(b.as_ptr() as *const Item, n as usize).iter().filter(|i| i.status <= 1 && name(i.name).starts_with(&start)).map(|i| i.value as f64).sum())
            };
            let r = sum(counters[0]).zip(sum(counters[1]));
            PdhCloseQuery(q);
            r
        }
    }
    pub fn cpu() -> Option<(u64, u64)> {
        let (mut idle, mut kernel, mut user) = (0, 0, 0); // the kernel's time contains the idle time
        (unsafe { GetSystemTimes(&mut idle, &mut kernel, &mut user) } != 0).then(|| ((kernel + user).saturating_sub(idle), kernel + user))
    }
    fn times(pid: u32) -> Option<[u64; 4]> {
        unsafe {
            let p = OpenProcess(0x1000, 0, pid); // PROCESS_QUERY_LIMITED_INFORMATION
            if p.is_null() { return None; }
            let mut t = [0u64; 4];
            let [a, b, c, d] = &mut t;
            let ok = GetProcessTimes(p, a, b, c, d) != 0;
            CloseHandle(p);
            ok.then_some(t)
        }
    }
    pub fn used(pid: u32) -> Option<u64> { times(pid).map(|t| t[2] + t[3]) }
    /// Bytes a process has read and written. IO_COUNTERS: how often it read, wrote and did other things, then the bytes of each.
    pub fn moved(pid: u32) -> Option<[u64; 2]> {
        unsafe {
            let p = OpenProcess(0x1000, 0, pid); // as in `times`
            if p.is_null() { return None; }
            let mut n = [0u64; 6];
            let ok = GetProcessIoCounters(p, &mut n) != 0;
            CloseHandle(p);
            ok.then_some([n[3], n[4]])
        }
    }
    /// When a process was started. Windows counts tenths of microseconds since 1601.
    pub fn started(pid: u32) -> Option<SystemTime> { Some(SystemTime::UNIX_EPOCH + Duration::from_micros((times(pid)?[0] / 10).checked_sub(11_644_473_600_000_000)?)) }
    /// A stable identity for this exact process, independent of PID reuse.
    pub fn process_start(pid: u32) -> Option<String> { Some(format!("windows:{}", times(pid)?[0])) }
    /// The process that listens on a port of this PC.
    pub fn listener(port: u16) -> Option<u32> {
        let mut size = 0;
        unsafe { GetExtendedTcpTable(std::ptr::null_mut(), &mut size, 0, 2, 3, 0); } // IPv4, TCP_TABLE_OWNER_PID_LISTENER
        let mut b = vec![0u32; size as usize / 4 + 64];
        size = 4 * b.len() as u32;
        if unsafe { GetExtendedTcpTable(b.as_mut_ptr(), &mut size, 0, 2, 3, 0) } != 0 { return None; }
        // a count, then state, address, port, address, port, process for each
        b[1..].chunks_exact(6).take(b[0] as usize).find(|r| (r[2] as u16).swap_bytes() == port).map(|r| r[5])
    }
}

#[cfg(not(windows))]
mod imp {
    use super::*;
    use std::path::{Path, PathBuf};
    extern "C" { fn sysconf(what: i32) -> i64; }
    fn text(p: impl AsRef<Path>) -> String { std::fs::read_to_string(p).map_or(String::new(), |s| s.trim().to_string()) }
    fn number(p: impl AsRef<Path>) -> Option<u64> { text(p).parse().ok() }
    fn all(dir: impl AsRef<Path>) -> Vec<PathBuf> { std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path()).collect() }

    pub struct Gpu(Option<(PathBuf, String)>);
    impl Gpu {
        pub fn new(card: Option<&Card>) -> Gpu { Gpu(card.map(|c| (Path::new("/sys/bus/pci/devices").join(&c.id), c.id.clone()))) }
        pub fn read(&self, pid: Option<u32>) -> Now {
            let Some((d, pci_id)) = &self.0 else { return Now::default() };
            let hwmons = all(d.join("hwmon"));
            let h = hwmons.iter().find(|p| text(p.join("name")) == "amdgpu").or_else(|| hwmons.first()).cloned();
            let temp = |h: &Path, label: &str| all(h).into_iter().find(|p| p.file_name().is_some_and(|n| n.to_string_lossy().ends_with("_label")) && text(p) == label).and_then(|p| hwmon_input_path(&p)).and_then(number);
            let small = |x: Option<u64>, by: u64| x.map(|x| (x / by) as u32);
            let used = number(d.join("mem_info_vram_used"));
            // when the driver has to move memory to RAM it still counts it for the process, but the card and the borrowed RAM show it
            let own = pid.and_then(|p| Some((on_card(p, pci_id)?.min(used?) as f64, number(d.join("mem_info_gtt_used")).unwrap_or(0) as f64)));
            let (clock, power, hot) = match h.as_deref() {
                Some(h) => (
                    small(number(h.join("freq1_input")), 1_000_000),
                    small(number(h.join("power1_average")).or_else(|| number(h.join("power1_input"))), 1_000_000),
                    small(temp(h, "junction").or_else(|| temp(h, "edge")).or_else(|| number(h.join("temp1_input"))), 1000),
                ),
                None => (None, None, None),
            };
            Now { load: small(number(d.join("gpu_busy_percent")), 1), memory: small(number(d.join("mem_busy_percent")), 1), clock, power, hot, own, ..Now::default() }
        }
    }
    /// Replaces a trailing `_label` suffix on the file name without touching parent directory names.
    pub(super) fn hwmon_input_path(label_path: &Path) -> Option<PathBuf> {
        let name = label_path.file_name()?.to_str()?;
        let stem = name.strip_suffix("_label")?;
        Some(label_path.with_file_name(format!("{stem}_input")))
    }
    fn parse_size_bytes(raw: &str) -> Option<u64> {
        let mut it = raw.split_whitespace();
        let n: u64 = it.next()?.parse().ok()?;
        let unit = it.next().unwrap_or("B");
        match unit {
            "B" | "bytes" => Some(n),
            "KiB" | "KB" | "kB" => n.checked_mul(1024),
            "MiB" | "MB" => n.checked_mul(1024 * 1024),
            "GiB" | "GB" => n.checked_mul(1024 * 1024 * 1024),
            _ => None,
        }
    }
    /// Sums `drm-memory-vram` across unique DRM client IDs bound to `pci_id`.
    pub(super) fn parse_fdinfo_vram(entries: &[String], pci_id: &str) -> Option<u64> {
        let want = pci_id.trim();
        let mut clients = std::collections::HashMap::<String, u64>::new();
        for text in entries {
            let (mut pdev, mut client, mut vram) = (None, None, None);
            for line in text.lines() {
                let Some((k, v)) = line.split_once(':') else { continue };
                match k.trim() {
                    "drm-pdev" => pdev = Some(v.trim()),
                    "drm-client-id" => client = Some(v.trim().to_string()),
                    "drm-memory-vram" => vram = parse_size_bytes(v.trim()),
                    _ => {}
                }
            }
            if !want.is_empty() && !pdev.is_some_and(|p| p.eq_ignore_ascii_case(want)) { continue; }
            if let (Some(id), Some(bytes)) = (client, vram) {
                let slot = clients.entry(id).or_insert(0);
                *slot = (*slot).max(bytes);
            }
        }
        (!clients.is_empty()).then(|| clients.values().sum())
    }
    /// Bytes that a process has on the card: prefers KFD per-process VRAM, falls back to DRM fdinfo.
    fn on_card(pid: u32, pci_id: &str) -> Option<u64> {
        let kfd = all(format!("/sys/class/kfd/kfd/proc/{pid}")).iter().filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("vram_"))).filter_map(number).max();
        if kfd.is_some() { return kfd; }
        let entries: Vec<String> = all(format!("/proc/{pid}/fdinfo")).into_iter().filter_map(|p| std::fs::read_to_string(p).ok()).collect();
        parse_fdinfo_vram(&entries, pci_id)
    }
    pub fn cpu() -> Option<(u64, u64)> {
        let s = text("/proc/stat");
        let t: Vec<u64> = s.lines().next()?.split_whitespace().skip(1).take(8).filter_map(|x| x.parse().ok()).collect(); // user nice system idle iowait ...
        let whole: u64 = t.iter().sum();
        Some((whole - t.get(3)? - t.get(4)?, whole))
    }
    /// The numbers of /proc/PID/stat after the name, which may contain anything.
    fn stat(pid: u32) -> Option<Vec<u64>> { Some(text(format!("/proc/{pid}/stat")).rsplit_once(')')?.1.split_whitespace().skip(1).map(|x| x.parse().unwrap_or(0)).collect()) }
    /// Bytes a process has read from drives and written to them.
    pub fn moved(pid: u32) -> Option<[u64; 2]> {
        let s = text(format!("/proc/{pid}/io"));
        let of = |k: &str| s.lines().find_map(|l| l.strip_prefix(k))?.trim().parse().ok();
        Some([of("read_bytes:")?, of("write_bytes:")?])
    }
    pub fn used(pid: u32) -> Option<u64> { let s = stat(pid)?; Some(s.get(10)? + s.get(11)?) }
    pub fn started(pid: u32) -> Option<SystemTime> {
        let boot: u64 = text("/proc/stat").lines().find_map(|l| l.strip_prefix("btime "))?.trim().parse().ok()?;
        let ticks = unsafe { sysconf(2) }.max(1) as f64; // _SC_CLK_TCK
        Some(SystemTime::UNIX_EPOCH + Duration::from_secs(boot) + Duration::from_secs_f64(*stat(pid)?.get(18)? as f64 / ticks))
    }
    /// The boot ID and kernel start tick identify one process across PID reuse.
    pub fn process_start(pid: u32) -> Option<String> {
        let boot = text("/proc/sys/kernel/random/boot_id");
        if boot.is_empty() { return None; }
        Some(format!("linux:{boot}:{}", stat(pid)?.get(18)?))
    }
    /// Whether a `/proc/<pid>/cmdline` argv vector launches `pyroclast serve` on `port`.
    pub(super) fn cmdline_serves_port(words: &[String], port: u16, is_same_exe: bool) -> bool {
        let Some(first) = words.first() else { return false };
        let exe_match = is_same_exe || Path::new(first).file_name().and_then(|n| n.to_str()) == Some("pyroclast");
        if !exe_match || !words.iter().any(|w| w == "serve") { return false; }
        let mut ports = None;
        let mut i = 1;
        while i < words.len() {
            if words[i] == "--port" {
                ports = words.get(i + 1).map(|s| s.as_str());
                break;
            }
            if let Some(v) = words[i].strip_prefix("--port=") {
                ports = Some(v);
                break;
            }
            i += 1;
        }
        let target = port.to_string();
        ports.unwrap_or("8083,8082").split(',').any(|p| p.trim() == target)
    }
    /// The key in a process command line, if it has an --api-key option.
    pub(super) fn cmdline_api_key(words: &[String]) -> Option<String> {
        let mut key = None;
        let mut i = 1;
        while i < words.len() {
            if words[i] == "--api-key" {
                key = Some(words.get(i + 1).cloned().unwrap_or_default());
                i += 2;
            } else if let Some(v) = words[i].strip_prefix("--api-key=") {
                key = Some(v.to_string());
                i += 1;
            } else { i += 1; }
        }
        key
    }
    /// Read a direct engine's key without printing it. The outer option says
    /// whether the process supplied enough information to know its key.
    pub(super) fn api_key(pid: u32) -> Option<Option<String>> {
        let line = std::fs::read(format!("/proc/{pid}/cmdline")).ok()?;
        let words: Vec<String> = line.split(|&b| b == 0).filter(|w| !w.is_empty()).map(|w| String::from_utf8_lossy(w).into_owned()).collect();
        let key = match cmdline_api_key(&words) {
            Some(key) => Some(key),
            None => {
                let env = std::fs::read(format!("/proc/{pid}/environ")).ok()?;
                env.split(|&b| b == 0).find_map(|entry| {
                    String::from_utf8_lossy(entry).strip_prefix("PYROCLAST_API_KEY=").map(|v| v.to_string())
                })
            }
        };
        Some(key.filter(|k| !k.is_empty()))
    }
    /// The Pyroclast that serves on a port.
    pub fn listener(port: u16) -> Option<u32> {
        all("/proc").iter().find_map(|p| {
            let pid: u32 = p.file_name()?.to_str()?.parse().ok()?;
            let line = std::fs::read(p.join("cmdline")).ok()?;
            if line.is_empty() { return None; }
            let words: Vec<String> = line.split(|&b| b == 0).filter(|w| !w.is_empty()).map(|w| String::from_utf8_lossy(w).into_owned()).collect();
            cmdline_serves_port(&words, port, super::super::pc::is_us(pid)).then_some(pid)
        })
    }
}

/// A directly launched engine's key, when the platform can read it.
/// The outer option is unknown; the inner one is an explicitly empty key.
#[cfg(not(windows))]
pub fn api_key(pid: u32) -> Option<Option<String>> { imp::api_key(pid) }
#[cfg(windows)]
pub fn api_key(_pid: u32) -> Option<Option<String>> { None }

/// A stable identity for this exact process, independent of PID reuse.
pub fn process_start(pid: u32) -> Option<String> { imp::process_start(pid) }

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(windows)]
    #[test] fn takes_the_card_with_the_most_memory() {
        for (sizes, want) in [(&[Some(2 << 30), Some(2 << 30), Some(24 << 30), Some(24 << 30)][..], 2), (&[Some(24 << 30), Some(2 << 30)], 0), (&[None, Some(16 << 30)], 1), (&[None], 0), (&[], 0)] { assert_eq!(imp::largest(sizes.iter().copied()), want, "{sizes:?}"); }
    }
    #[test] fn sees_this_process() {
        let me = std::process::id();
        let age = SystemTime::now().duration_since(started(me).unwrap()).unwrap_or_default();
        assert!(age < Duration::from_secs(3600), "{age:?}");
        let mut s = Sensors { card: imp::Gpu::new(None), before: Times::default(), moved: None };
        assert!(s.read(Some(me)).cpu.is_none()); // nothing to compare with yet
        let t = std::time::Instant::now();
        let file = std::env::temp_dir().join(format!("pyroclast-sensors-{me}"));
        std::fs::write(&file, vec![1u8; 4 << 20]).unwrap();
        std::fs::remove_file(&file).unwrap();
        while t.elapsed() < Duration::from_millis(300) { std::hint::black_box(t); }
        let n = s.read(Some(me));
        assert!(n.cpu.unwrap() > 0.0 && n.own_cpu.unwrap() > 0.0 && n.own_cpu.unwrap() <= 100.0, "{n:?}");
        #[cfg(windows)] {
            assert!(n.files.unwrap()[1] > 0.0, "{n:?}");
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            assert_eq!(listener(l.local_addr().unwrap().port()), Some(me));
        }
    }
    #[cfg(not(windows))]
    #[test] fn direct_process_key_options() {
        let argv = |xs: &[&str]| xs.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(imp::cmdline_api_key(&argv(&["pyroclast", "serve"])), None);
        assert_eq!(imp::cmdline_api_key(&argv(&["pyroclast", "serve", "--api-key", "secret"])), Some("secret".into()));
        assert_eq!(imp::cmdline_api_key(&argv(&["pyroclast", "serve", "--api-key=one", "--api-key", "two"])), Some("two".into()));
        assert_eq!(imp::cmdline_api_key(&argv(&["pyroclast", "serve", "--api-key="])), Some("".into()));
    }
    #[cfg(not(windows))]
    #[test] fn linux_sensor_helpers() {
        use std::path::Path;
        assert_eq!(imp::hwmon_input_path(Path::new("/sys/my_label/hwmon0/temp2_label")), Some(Path::new("/sys/my_label/hwmon0/temp2_input").to_path_buf()));
        assert_eq!(imp::hwmon_input_path(Path::new("/sys/hwmon0/temp2_input")), None);
        let fdinfo = vec![
            "drm-pdev:\t0000:03:00.0\ndrm-client-id:\t7\ndrm-memory-vram:\t1024 KiB\n".to_string(),
            "drm-pdev:\t0000:03:00.0\ndrm-client-id:\t7\ndrm-memory-vram:\t1024 KiB\n".to_string(),
            "drm-pdev:\t0000:03:00.0\ndrm-client-id:\t8\ndrm-memory-vram:\t2 MiB\n".to_string(),
            "drm-pdev:\t0000:09:00.0\ndrm-client-id:\t9\ndrm-memory-vram:\t4 GiB\n".to_string(),
        ];
        assert_eq!(imp::parse_fdinfo_vram(&fdinfo, "0000:03:00.0"), Some(1024 * 1024 + 2 * 1024 * 1024));
        assert_eq!(imp::parse_fdinfo_vram(&fdinfo, "0000:aa:00.0"), None);
        let argv = |xs: &[&str]| xs.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(!imp::cmdline_serves_port(&[], 8083, false));
        assert!(imp::cmdline_serves_port(&argv(&["/opt/pyroclast", "serve"]), 8083, false));
        assert!(imp::cmdline_serves_port(&argv(&["pyroclast", "serve"]), 8082, false));
        assert!(!imp::cmdline_serves_port(&argv(&["my-pyroclast", "serve"]), 8083, false));
        assert!(imp::cmdline_serves_port(&argv(&["my-bin", "serve", "--port", "9001"]), 9001, true));
        assert!(imp::cmdline_serves_port(&argv(&["/usr/bin/pyroclast", "serve", "--port=9002,9003"]), 9003, false));
        assert!(!imp::cmdline_serves_port(&argv(&["/usr/bin/pyroclast", "serve", "--port=9002"]), 8083, false));
    }
}
