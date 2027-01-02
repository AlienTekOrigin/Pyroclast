// Experts that fit into neither VRAM nor RAM stay in the model file on the SSD. This brings them into RAM when one is needed, with the
// loader's own code, so the bytes are the same. The file is only ever read.
use crate::gguf::{Aligned, Gguf};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// This many threads read, or twice as many if experts come in many pieces.
pub const THREADS: usize = 8;
/// Longest wait for the drive while the GPU waits too. Windows restarts the graphics driver after two seconds.
pub const PATIENCE: Duration = Duration::from_millis(1200);

/// Parts of experts to read: (expert, part). `landed`: when the last one arrived; `why`: what is wrong with the drive at the moment.
#[derive(Default)]
pub struct Fetch { queue: Mutex<VecDeque<(u32, u8)>>, wake: Condvar, pub count: AtomicU64, landed: Mutex<Option<Instant>>, why: Mutex<String>, /// parts that are being read
    busy: AtomicUsize }
impl Fetch {
    /// `first`: before everything else that waits.
    pub fn ask(&self, e: usize, parts: std::ops::Range<u8>, first: bool) {
        let mut q = self.queue.lock().unwrap();
        for p in parts { if first { q.push_front((e as u32, p)) } else { q.push_back((e as u32, p)) } }
        drop(q);
        self.count.fetch_add(1, Relaxed);
        self.wake.notify_all();
    }
    fn next(&self) -> (u32, u8) {
        let mut q = self.queue.lock().unwrap();
        loop { if let Some(x) = q.pop_front() { return x; } q = self.wake.wait(q).unwrap(); }
    }
    /// Whether the drive has delivered nothing at all for `secs` seconds while someone waited, since `t`. One that is slow, or refuses a read
    /// now and then, does deliver something in that time: then the experts are late, but nothing is lost.
    pub fn stuck(&self, t: Instant, secs: u64) -> bool {
        t.elapsed().as_secs() >= secs && self.landed.lock().unwrap().is_none_or(|l| l.elapsed().as_secs() >= secs)
    }
    /// For the message after that: whether the drive refuses, or is silent, or was never asked (issue 101 was that).
    pub fn why(&self) -> String {
        let (w, n) = (self.why.lock().unwrap(), self.queue.lock().unwrap().len() + self.busy.load(Relaxed));
        if !w.is_empty() { format!(" It refuses to read: {w}") } else if n > 0 { format!(" It has not answered {n} reads, and reported no error") } else { " Nothing is being read, so this is a mistake in Pyroclast and not the drive: please report it".into() }
    }
    /// Reads one part, and tries again for as long as that fails: whoever waits for it decides when it is enough.
    fn bring(&self, what: &str, mut read: impl FnMut() -> Result<(), String>, pause: impl Fn(Duration)) {
        let mut tries = 0u32;
        while let Err(x) = read() {
            if tries == 3 { crate::logging::warn(format!("{what} from the SSD: {x}. Trying on")); }
            *self.why.lock().unwrap() = x;
            pause(Duration::from_millis(20 << tries.min(5)));
            tries += 1;
        }
        if tries > 0 { self.why.lock().unwrap().clear(); }
        if tries > 3 { crate::logging::info_err(format!("{what} from the SSD: there now, after {tries} tries")); }
        *self.landed.lock().unwrap() = Some(Instant::now());
    }
    /// `read` loads one part of one expert; `parts`: how many it has when it is needed at once.
    pub fn start(self: &Arc<Self>, g: &Gguf, parts: u8, read: Arc<dyn Fn(&Gguf, usize, usize, &mut Aligned) -> Result<(), String> + Send + Sync>) -> Result<(), String> {
        for i in 0..(parts as usize).clamp(THREADS, 2 * THREADS) {
            let (me, g, read) = (self.clone(), g.twin()?, read.clone());
            std::thread::Builder::new().name(format!("experts from the SSD {i}")).spawn(move || {
                let mut buf = Aligned::new();
                loop {
                    let (e, p) = me.next();
                    me.busy.fetch_add(1, Relaxed);
                    me.bring(&format!("expert {e}"), || read(&g, e as usize, p as usize, &mut buf), std::thread::sleep);
                    me.busy.fetch_sub(1, Relaxed);
                }
            }).map_err(|e| e.to_string())?;
        }
        Ok(())
    }
}

#[test] fn a_refused_read_is_tried_again() {
    let f = Fetch::default();
    let (mut left, slept) = (9, std::cell::Cell::new(0));
    f.bring("expert 1", || { left -= 1; if left > 0 { Err("busy".into()) } else { Ok(()) } }, |d| slept.set(slept.get() + d.as_millis()));
    assert_eq!((left, slept.get()), (0, 20 + 40 + 80 + 160 + 320 + 3 * 640));
    assert!(f.why.lock().unwrap().is_empty());
}
#[test] fn says_why_nothing_arrives() {
    let f = Fetch::default();
    assert!(f.why().contains("mistake in Pyroclast"));
    f.ask(3, 0..2, false);
    assert!(f.why().contains("not answered 2 reads"));
    *f.why.lock().unwrap() = "busy".into();
    assert_eq!(f.why(), " It refuses to read: busy");
}
#[test] fn only_a_drive_that_delivers_nothing_is_stuck() {
    let f = Fetch::default();
    let Some(long_ago) = Instant::now().checked_sub(Duration::from_secs(90)) else { return };
    assert!(f.stuck(long_ago, 60) && !f.stuck(Instant::now(), 60));
    // something else arrived meanwhile: a long queue, not a dead drive
    f.bring("expert 2", || Ok(()), |_| ());
    assert!(!f.stuck(long_ago, 60));
    *f.landed.lock().unwrap() = Some(long_ago);
    assert!(f.stuck(long_ago, 60));
}
