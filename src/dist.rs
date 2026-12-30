//! Opt-in two-device runtime checks and small host-staged collectives.
//!
//! This is the first distributed milestone, not a distributed inference engine. The existing engine
//! continues to use `hip`'s single-device API. These types make device ownership explicit so the next
//! phases can add model sharding without guessing which HIP context a handle belongs to.
use crate::hip::{self, Device, DevicePtr, DeviceStream};
use std::ptr;

const TEST_BYTES: usize = 4096;
const MIN_TEST_FREE: usize = 64 << 20;
const EP_EXPERTS: usize = 512;
const EP_RANKS: usize = 2;

/// Whole-expert ownership for the first EP prototype: each 512-expert block is split into two
/// contiguous ranges. The global expert ID remains the ID used by the model and its metadata.
pub fn expert_owner(id: usize) -> usize { (id % EP_EXPERTS) / (EP_EXPERTS / EP_RANKS) }
/// Target experts are sharded. The MTP block follows them in global ID
/// order and its router always evaluates the full block on each device.
pub fn owns_expert(rank: usize, id: usize, target_count: usize) -> bool {
    id >= target_count || expert_owner(id) == rank
}
pub fn local_expert(id: usize) -> usize { id % (EP_EXPERTS / EP_RANKS) }

/// A disconnect between two independent reads would strand one rank in the
/// next GPU exchange. Publish one decision per chunk and consume it on both
/// workers before rank zero can overwrite it for the next chunk.
pub fn ep_cancelled(rank: usize, cancel: &std::sync::atomic::AtomicBool) -> bool {
    use std::sync::{Barrier, LazyLock, atomic::{AtomicBool, Ordering::Relaxed}};
    static SYNC: LazyLock<Barrier> = LazyLock::new(|| Barrier::new(EP_RANKS));
    static STOP: AtomicBool = AtomicBool::new(false);
    if rank == 0 { STOP.store(cancel.load(Relaxed), Relaxed); }
    SYNC.wait();
    let stop = STOP.load(Relaxed);
    SYNC.wait();
    stop
}

/// Rank zero's number on both ranks, for a choice that depends on a clock. Both workers call it at the same point.
pub fn ep_agree(rank: usize, x: f32) -> f32 {
    use std::sync::{Barrier, LazyLock, atomic::{AtomicU32, Ordering::Relaxed}};
    static SYNC: LazyLock<Barrier> = LazyLock::new(|| Barrier::new(EP_RANKS));
    static SAID: AtomicU32 = AtomicU32::new(0);
    if rank == 0 { SAID.store(x.to_bits(), Relaxed); }
    SYNC.wait();
    let y = f32::from_bits(SAID.load(Relaxed));
    SYNC.wait();
    y
}

/// FNV-1a over 8-byte words.
pub fn print_of(b: &[u8]) -> u64 {
    b.chunks(8).fold(0xcbf29ce484222325, |h, c| { let mut w = [0u8; 8]; w[..c.len()].copy_from_slice(c); (h ^ u64::from_le_bytes(w)).wrapping_mul(0x100000001b3) })
}

/// The EP mailbox registry. Each rank engine posts its partial-sum buffer and its exchange flag here when
/// it is built; a rank finds the peer's pointers lazily at its first MoE exchange, because the peer may
/// still be constructing its engine on another thread. Rank mode implies the peer exists. The pointers are
/// kept as addresses because a `static` must be `Sync`, and `*mut u8` is not `Send`.
static EP_MAILBOX: std::sync::OnceLock<std::sync::Mutex<[Option<(usize, usize)>; EP_RANKS]>> = std::sync::OnceLock::new();
/// Posts this rank's mailbox: `mine` is the two-slot partial-sum buffer, `flag` the exchange flag.
pub fn ep_register(rank: usize, mine: *mut u8, flag: *mut u8) {
    assert!(rank < EP_RANKS, "EP rank {rank} is outside the {EP_RANKS}-rank layout");
    let mut m = EP_MAILBOX.get_or_init(Default::default).lock().unwrap_or_else(|p| p.into_inner());
    if let Some((old, _)) = m[rank] { assert!(old == mine as usize, "EP rank {rank} posted its mailbox twice"); }
    m[rank] = Some((mine as usize, flag as usize));
}
/// The peer's mailbox, waiting (bounded) for the peer to post it.
pub fn ep_peer(rank: usize) -> (*mut u8, *mut u8) {
    assert!(rank < EP_RANKS, "EP rank {rank} is outside the {EP_RANKS}-rank layout");
    let start = std::time::Instant::now();
    loop {
        let slot = { let m = EP_MAILBOX.get_or_init(Default::default).lock().unwrap_or_else(|p| p.into_inner()); m[1 - rank] };
        if let Some((mine, flag)) = slot { return (mine as *mut u8, flag as *mut u8); }
        if start.elapsed().as_secs() > 60 { panic!("the other rank never posted its EP mailbox: are both rank engines running?"); }
        std::thread::yield_now();
    }
}

/// Counts what the ranks get done on the CPU's side: exchanges they queue and pictures they read. See `ep_progress`.
static BEATS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub fn ep_beat() { BEATS.fetch_add(1, std::sync::atomic::Ordering::Relaxed); }
/// Changes as long as the ranks get on: the beats, and the flags that both GPUs post after every exchange.
pub fn ep_progress() -> (u64, [u32; EP_RANKS]) {
    let m = EP_MAILBOX.get_or_init(Default::default).lock().unwrap_or_else(|p| p.into_inner());
    let flags = m.map(|x| x.map_or(0, |(_, flag)| unsafe { std::ptr::read_volatile(flag as *const u32) }));
    (BEATS.load(std::sync::atomic::Ordering::Relaxed), flags)
}

/// Where each rank's half of the output head lies in its VRAM (weights, scales), for the other rank's `d_learn`.
static HEADS: std::sync::Mutex<[Option<(crate::hip::Ptr, crate::hip::Ptr)>; EP_RANKS]> = std::sync::Mutex::new([None; EP_RANKS]);
/// Posts this rank's half and waits (bounded) for the peer's; returns both, by rank.
pub fn head_halves(rank: usize, w: crate::hip::Ptr, s: crate::hip::Ptr) -> [(crate::hip::Ptr, crate::hip::Ptr); EP_RANKS] {
    let look = || HEADS.lock().unwrap_or_else(|p| p.into_inner());
    look()[rank] = Some((w, s));
    let start = std::time::Instant::now();
    loop {
        if let [Some(a), Some(b)] = *look() { return [a, b]; }
        if start.elapsed().as_secs() > 60 { panic!("the other rank never posted its half of the output head: are both rank engines running?"); }
        std::thread::yield_now();
    }
}

/// One rank's device and its ordered command stream.
pub struct Rank {
    pub device: Device,
    pub stream: DeviceStream,
}
impl Rank {
    pub fn open(index: i32) -> Result<Rank, String> {
        let device = Device::open(index)?;
        let stream = device.stream()?;
        Ok(Rank { device, stream })
    }
    pub fn alloc(&self, n: usize) -> Result<DevicePtr, String> { self.device.malloc(n) }
    pub fn host_alloc(&self, n: usize) -> Result<*mut u8, String> { self.device.host_alloc(n, false) }
}

fn gib(n: usize) -> f64 { n as f64 / (1u64 << 30) as f64 }

pub(crate) fn parse_indices(s: &str) -> Result<Vec<i32>, String> {
    let mut out = vec![];
    for part in s.split(',') {
        let part = part.trim();
        if part.is_empty() { return Err("--gpu expects two comma-separated device indices, such as 0,1".into()); }
        let index = part.parse::<i32>().map_err(|_| format!("--gpu: '{part}' is not a device index"))?;
        if index < 0 { return Err(format!("--gpu: device index {index} is negative")); }
        if out.contains(&index) { return Err(format!("--gpu: device {index} was requested twice")); }
        out.push(index);
    }
    if out.len() != 2 { return Err("two devices are needed; use --gpu 0,1".into()); }
    Ok(out)
}

fn default_indices() -> Result<Vec<i32>, String> {
    let mut cards: Vec<_> = hip::gpu_list().into_iter().filter(|g| g.supported() && !g.integrated).collect();
    cards.sort_by(|a, b| b.total.cmp(&a.total).then_with(|| a.index.cmp(&b.index)));
    if cards.len() < 2 { return Err("dist-test needs two supported, non-integrated GPUs; use --gpu INDEX,INDEX".into()); }
    Ok(vec![cards[0].index, cards[1].index])
}

fn two_hosts(ranks: &[Rank; 2], n: usize) -> Result<[*mut u8; 2], String> {
    let a = ranks[0].host_alloc(n)?;
    match ranks[1].host_alloc(n) {
        Ok(b) => Ok([a, b]),
        Err(e) => { let _ = ranks[0].device.host_free(a); Err(e) }
    }
}
fn free_two_hosts(ranks: &[Rank; 2], h: [*mut u8; 2]) {
    for r in 0..2 { let _ = ranks[r].device.host_free(h[r]); }
}
fn to_host(rank: &Rank, host: *mut u8, source: DevicePtr, n: usize) -> Result<(), String> {
    rank.stream.copy_d2h(host, source, n)?;
    rank.stream.sync()
}
fn from_host(rank: &Rank, host: *const u8, destination: DevicePtr, n: usize) -> Result<(), String> {
    rank.stream.copy_h2d(destination, host, n)?;
    rank.stream.sync()
}
fn read_bytes(rank: &Rank, source: DevicePtr, n: usize) -> Result<Vec<u8>, String> {
    let host = rank.host_alloc(n)?;
    let result = (|| {
        to_host(rank, host, source, n)?;
        Ok(unsafe { std::slice::from_raw_parts(host, n) }.to_vec())
    })();
    let _ = rank.device.host_free(host);
    result
}
fn read_f32(rank: &Rank, source: DevicePtr, n: usize) -> Result<Vec<f32>, String> {
    let bytes = read_bytes(rank, source, n * 4)?;
    Ok(bytes.chunks_exact(4).map(|b| f32::from_ne_bytes([b[0], b[1], b[2], b[3]])).collect())
}
fn upload_f32(rank: &Rank, destination: DevicePtr, values: &[f32]) -> Result<(), String> {
    let host = rank.host_alloc(values.len() * 4)?;
    let result = (|| {
        for (i, &v) in values.iter().enumerate() { unsafe { *((host as *mut f32).add(i)) = v; } }
        from_host(rank, host, destination, values.len() * 4)
    })();
    let _ = rank.device.host_free(host);
    result
}
fn upload_bytes(rank: &Rank, destination: DevicePtr, values: &[u8]) -> Result<(), String> {
    let host = rank.host_alloc(values.len())?;
    let result = (|| {
        unsafe { ptr::copy_nonoverlapping(values.as_ptr(), host, values.len()) };
        from_host(rank, host, destination, values.len())
    })();
    let _ = rank.device.host_free(host);
    result
}

/// Device-bound allocation, module launch, and event checks. The two ranks write different values,
/// so a launch accidentally left on the first card cannot pass the second rank's check.
fn test_launch(ranks: &[Rank; 2]) -> Result<(), String> {
    for rank in ranks {
        let p = rank.alloc(TEST_BYTES)?;
        let result = (|| {
            rank.stream.zero(p, TEST_BYTES)?;
            let module = rank.device.module(rank.device.gpu().probe())?;
            let kernel = module.get("p_touch")?;
            let value = (rank.device.index() + 1) as u32;
            rank.stream.launch(kernel, (1, 1), 64, &(p.ptr, value))?;
            rank.stream.sync()?;
            let got = read_bytes(rank, p, 4)?;
            if got != value.to_ne_bytes() { return Err(format!("device {} launched p_touch with {got:?}, expected {:?}", rank.device.index(), value.to_ne_bytes())); }
            let event = rank.device.event()?;
            rank.stream.record(event)?;
            rank.stream.record(event)?; // re-recording must not use a pending event
            rank.stream.wait_event(event)?;
            event.wait()?;
            event.free()?;
            module.free()?;
            Ok(())
        })();
        let _ = rank.device.free(p);
        result?;
    }
    Ok(())
}

/// Reject cross-device pointer use before HIP sees it, and reject an invalid device index.
fn test_device_checks(ranks: &[Rank; 2]) -> Result<(), String> {
    let a = ranks[0].alloc(4)?;
    let b = ranks[1].alloc(4)?;
    let wrong_copy = ranks[0].stream.copy_d2d(a, b, 4);
    let invalid = Device::open(999);
    let _ = ranks[0].device.free(a);
    let _ = ranks[1].device.free(b);
    if wrong_copy.is_ok() { return Err("a stream accepted a pointer owned by another device".into()); }
    if invalid.is_ok() { return Err("opening nonexistent HIP device 999 unexpectedly succeeded".into()); }
    Ok(())
}

/// Tests direct peer copy when HIP offers it, and the pinned-host fallback otherwise. The source is
/// synchronized before a peer copy; the destination stream is synchronized before the host reads it.
fn test_peer_copy(ranks: &[Rank; 2], direct: bool) -> Result<(), String> {
    let a = ranks[0].alloc(TEST_BYTES)?;
    let b = ranks[1].alloc(TEST_BYTES)?;
    let ha = ranks[0].host_alloc(TEST_BYTES)?;
    let hb = ranks[1].host_alloc(TEST_BYTES)?;
    let result = (|| {
        for i in 0..TEST_BYTES { unsafe { *ha.add(i) = (i % 251) as u8; } }
        from_host(&ranks[0], ha, a, TEST_BYTES)?;
        if direct {
            ranks[1].stream.copy_peer_ordered(&ranks[0].stream, b, a, TEST_BYTES)?;
            ranks[1].stream.sync()?;
        } else {
            // Host memory is allocated in each rank's own HIP context. Copy through the CPU rather
            // than assuming a mapping made by one context is valid in the other.
            to_host(&ranks[0], ha, a, TEST_BYTES)?;
            unsafe { ptr::copy_nonoverlapping(ha, hb, TEST_BYTES) };
            from_host(&ranks[1], hb, b, TEST_BYTES)?;
        }
        let got = read_bytes(&ranks[1], b, TEST_BYTES)?;
        let want: Vec<u8> = (0..TEST_BYTES).map(|i| (i % 251) as u8).collect();
        if got != want { return Err("peer/host-staged copy returned different bytes".into()); }
        // Events are device-local in HIP. Record and wait on the destination device before reading
        // its staged result; cross-device host staging uses the source stream's synchronization above.
        let event = ranks[1].device.event()?;
        ranks[1].stream.record(event)?;
        ranks[1].stream.wait_event(event)?;
        event.wait()?;
        event.free()?;
        Ok(())
    })();
    let _ = ranks[0].device.host_free(ha);
    let _ = ranks[1].device.host_free(hb);
    let _ = ranks[0].device.free(a);
    let _ = ranks[1].device.free(b);
    result
}

/// Two-rank f32 all-reduce through pinned host staging. Rank order is fixed, so the addition order
/// is deterministic and does not depend on atomics or arrival order. `n` is a byte count.
pub fn all_reduce_f32(ranks: &[Rank; 2], input: [DevicePtr; 2], output: [DevicePtr; 2], n: usize) -> Result<(), String> {
    if n % 4 != 0 { return Err("all_reduce_f32 needs a multiple of four bytes".into()); }
    let host = two_hosts(ranks, n)?;
    let result = (|| {
        for r in 0..2 { to_host(&ranks[r], host[r], input[r], n)?; }
        for i in 0..n / 4 {
            let mut sum = 0.0f32;
            for r in 0..2 { sum += unsafe { *((host[r] as *const f32).add(i)) }; }
            for r in 0..2 { unsafe { *((host[r] as *mut f32).add(i)) = sum; } }
        }
        for r in 0..2 { from_host(&ranks[r], host[r], output[r], n)?; }
        Ok(())
    })();
    free_two_hosts(ranks, host);
    result
}

/// Two-rank byte all-gather. Input `r` occupies bytes `r*n..(r+1)*n` of every output.
pub fn all_gather(ranks: &[Rank; 2], input: [DevicePtr; 2], output: [DevicePtr; 2], n: usize) -> Result<(), String> {
    let host = two_hosts(ranks, 2 * n)?;
    let result = (|| {
        for r in 0..2 {
            ranks[r].stream.copy_d2h(unsafe { host[r].add(r * n) }, input[r], n)?;
            ranks[r].stream.sync()?;
        }
        // Each host already contains its own segment. Fill the other segment from the other rank.
        for destination in 0..2 {
            for source in 0..2 {
                if destination != source {
                    unsafe { ptr::copy_nonoverlapping(host[source].add(source * n), host[destination].add(source * n), n) };
                }
            }
        }
        for r in 0..2 { from_host(&ranks[r], host[r], output[r], 2 * n)?; }
        Ok(())
    })();
    free_two_hosts(ranks, host);
    result
}

/// Two-rank byte all-to-all. Each input is `[to rank 0, to rank 1]`; each output is
/// `[from rank 0, from rank 1]`, with `n` bytes in each part.
pub fn all_to_all(ranks: &[Rank; 2], input: [DevicePtr; 2], output: [DevicePtr; 2], n: usize) -> Result<(), String> {
    let send = two_hosts(ranks, 2 * n)?;
    let recv = two_hosts(ranks, 2 * n)?;
    let result = (|| {
        for r in 0..2 { to_host(&ranks[r], send[r], input[r], 2 * n)?; }
        for destination in 0..2 {
            for source in 0..2 {
                unsafe { ptr::copy_nonoverlapping(send[source].add(destination * n), recv[destination].add(source * n), n) };
            }
        }
        for r in 0..2 { from_host(&ranks[r], recv[r], output[r], 2 * n)?; }
        Ok(())
    })();
    free_two_hosts(ranks, send);
    free_two_hosts(ranks, recv);
    result
}

fn test_collectives(ranks: &[Rank; 2]) -> Result<(), String> {
    let input = [ranks[0].alloc(16)?, ranks[1].alloc(16)?];
    let output = [ranks[0].alloc(16)?, ranks[1].alloc(16)?];
    let result = (|| {
        upload_f32(&ranks[0], input[0], &[1.0, 2.0, 3.0, 4.0])?;
        upload_f32(&ranks[1], input[1], &[10.0, 20.0, 30.0, 40.0])?;
        all_reduce_f32(ranks, input, output, 4 * std::mem::size_of::<f32>())?;
        for r in 0..2 {
            let got = read_f32(&ranks[r], output[r], 4)?;
            if got != [11.0, 22.0, 33.0, 44.0] { return Err(format!("all-reduce on rank {r} returned {got:?}")); }
        }

        upload_bytes(&ranks[0], input[0], &[1, 2, 3, 4])?;
        upload_bytes(&ranks[1], input[1], &[5, 6, 7, 8])?;
        all_gather(ranks, input, output, 4)?;
        for r in 0..2 {
            let got = read_bytes(&ranks[r], output[r], 8)?;
            if got != [1, 2, 3, 4, 5, 6, 7, 8] { return Err(format!("all-gather on rank {r} returned {got:?}")); }
        }

        upload_bytes(&ranks[0], input[0], &[1, 2, 3, 4, 5, 6, 7, 8])?;
        upload_bytes(&ranks[1], input[1], &[9, 10, 11, 12, 13, 14, 15, 16])?;
        all_to_all(ranks, input, output, 4)?;
        let want = [[1, 2, 3, 4, 9, 10, 11, 12], [5, 6, 7, 8, 13, 14, 15, 16]];
        for r in 0..2 {
            let got = read_bytes(&ranks[r], output[r], 8)?;
            if got != want[r] { return Err(format!("all-to-all on rank {r} returned {got:?}, expected {:?}", want[r])); }
        }
        Ok(())
    })();
    for r in 0..2 {
        let _ = ranks[r].device.free(input[r]);
        let _ = ranks[r].device.free(output[r]);
    }
    result
}

/// Synthetic EP dispatch: every token goes to one whole expert on each rank, each rank computes a
/// local result, and the results return to the token's source in rank order. The arithmetic is done
/// on the host here; the device transfers and collective ordering are the part under test.
fn test_ep_dispatch(ranks: &[Rank; 2]) -> Result<(), String> {
    const WIDTH: usize = 4;
    let bytes = WIDTH * std::mem::size_of::<f32>();
    let input = [ranks[0].alloc(2 * bytes)?, ranks[1].alloc(2 * bytes)?];
    let output = [ranks[0].alloc(2 * bytes)?, ranks[1].alloc(2 * bytes)?];
    let tokens = [[1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]];
    let result = (|| {
        // Use the first local expert on each rank as the synthetic whole expert.
        for r in 0..2 {
            let id = r * (EP_EXPERTS / EP_RANKS);
            if expert_owner(id) != r || local_expert(id) != 0 { return Err(format!("wrong EP ownership for expert {id}")); }
        }
        // Each source sends its token to both expert owners. The two parts are [to rank 0, to rank 1].
        for r in 0..2 {
            let mut sent = [0.0; 2 * WIDTH];
            for destination in 0..2 { sent[destination * WIDTH..(destination + 1) * WIDTH].copy_from_slice(&tokens[r]); }
            upload_f32(&ranks[r], input[r], &sent)?;
        }
        all_to_all(ranks, input, output, bytes)?;
        for r in 0..2 {
            let received = read_f32(&ranks[r], output[r], 2 * WIDTH)?;
            for source in 0..2 {
                if received[source * WIDTH..(source + 1) * WIDTH] != tokens[source] {
                    return Err(format!("EP dispatch on rank {r} received the wrong token from rank {source}"));
                }
            }
        }

        // Rank r owns one synthetic expert. Return its result to the source of each received token.
        for r in 0..2 {
            let received = read_f32(&ranks[r], output[r], 2 * WIDTH)?;
            let mut returned = [0.0; 2 * WIDTH];
            for source in 0..2 {
                for i in 0..WIDTH { returned[source * WIDTH + i] = received[source * WIDTH + i] * (r + 1) as f32; }
            }
            upload_f32(&ranks[r], input[r], &returned)?;
        }
        all_to_all(ranks, input, output, bytes)?;
        for destination in 0..2 {
            // The returned parts are [from rank 0, from rank 1]. Reduce in that fixed order.
            let returned = read_f32(&ranks[destination], output[destination], 2 * WIDTH)?;
            for i in 0..WIDTH {
                let first = returned[i];
                let second = returned[WIDTH + i];
                if first != tokens[destination][i] || second != 2.0 * tokens[destination][i] {
                    return Err(format!("EP return on rank {destination} returned [{first}, {second}]"));
                }
                let merged = first + second;
                if merged != 3.0 * tokens[destination][i] { return Err(format!("EP merge on rank {destination} returned {merged}")); }
            }
        }
        Ok(())
    })();
    for r in 0..2 {
        let _ = ranks[r].device.free(input[r]);
        let _ = ranks[r].device.free(output[r]);
    }
    result
}

/// `pyroclast dist-test [--gpu 0,1]`: no model is loaded and no existing inference process is touched.
pub fn run(a: &crate::Args) -> Result<(), String> {
    hip::init(None)?;
    let indices = match a.str("gpu") { Some(s) => parse_indices(s)?, None => default_indices()? };
    let mut ranks = vec![];
    for &index in &indices { ranks.push(Rank::open(index)?); }
    let ranks: [Rank; 2] = ranks.try_into().map_err(|_| "dist-test needs exactly two ranks".to_string())?;
    let result = (|| {
        for rank in &ranks {
            let (free, total) = rank.device.mem_info()?;
            println!("GPU {}            {} ({}) | {:.1} of {:.1} GiB free by HIP's count", rank.device.index(), rank.device.gpu().name, rank.device.gpu().chip, gib(free), gib(total));
            if free < MIN_TEST_FREE { return Err(format!("device {} has only {:.1} MiB free; refusing to run the synthetic allocation test", rank.device.index(), free as f64 / 1048576.0)); }
        }
        let ab = ranks[0].device.can_access_peer(&ranks[1].device)?;
        let ba = ranks[1].device.can_access_peer(&ranks[0].device)?;
        let direct = ab && ba;
        if direct {
            ranks[0].device.enable_peer_access(&ranks[1].device)?;
            ranks[1].device.enable_peer_access(&ranks[0].device)?;
        }
        println!("peer access      GPU {} -> {} : {}, GPU {} -> {} : {}; direct copies {}", ranks[0].device.index(), ranks[1].device.index(), ab, ranks[1].device.index(), ranks[0].device.index(), ba, if direct { "enabled" } else { "unavailable; host staging will be tested" });
        test_device_checks(&ranks)?;
        test_launch(&ranks)?;
        test_peer_copy(&ranks, direct)?;
        test_collectives(&ranks)?;
        test_ep_dispatch(&ranks)?;
        println!("distributed synthetic tests passed on devices {}, {} (host-staged collectives and EP dispatch; no model loaded)", indices[0], indices[1]);
        Ok(())
    })();
    for rank in &ranks { let _ = rank.stream.free(); }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parses_two_distinct_device_indices() {
        assert_eq!(parse_indices("0,1").unwrap(), [0, 1]);
        assert_eq!(parse_indices(" 2, 0 ").unwrap(), [2, 0]);
        assert!(parse_indices("0").is_err());
        assert!(parse_indices("0,0").is_err());
        assert!(parse_indices("0,x").is_err());
        assert!(parse_indices("-1,0").is_err());
    }

    #[test]
    fn target_partitions_are_disjoint_and_mtp_is_replicated() {
        let target = 28 * EP_EXPERTS;
        let mut counts = [0; 2];
        for id in 0..target + EP_EXPERTS {
            let owners = [0, 1].map(|r| owns_expert(r, id, target));
            assert_eq!(owners[0] && owners[1], id >= target);
            assert!(owners[0] || owners[1]);
            for r in 0..2 { counts[r] += owners[r] as usize; }
        }
        assert_eq!(counts, [7168 + 512; 2]);
    }
    #[test]
    fn both_ranks_take_the_same_chunk_decision() {
        use std::sync::atomic::AtomicBool;
        std::thread::scope(|s| {
            for rank in 0..2 {
                s.spawn(move || {
                    for i in 0..64 {
                        let stop = i % 3 == 0;
                        assert_eq!(ep_cancelled(rank, &AtomicBool::new(stop ^ (rank == 1))), stop);
                    }
                });
            }
        });
    }
    #[test]
    fn whole_expert_ownership_preserves_global_ids() {
        for block in 0..3 {
            for local in 0..EP_EXPERTS {
                let id = block * EP_EXPERTS + local;
                let owner = expert_owner(id);
                assert!(owner < EP_RANKS);
                assert_eq!(local_expert(id) + owner * (EP_EXPERTS / EP_RANKS), local);
            }
        }
        assert_eq!(expert_owner(0), 0);
        assert_eq!(expert_owner(255), 0);
        assert_eq!(expert_owner(256), 1);
        assert_eq!(expert_owner(511), 1);
        assert_eq!(expert_owner(512), 0);
        assert_eq!(expert_owner(512 + 256), 1);
    }
}
