// Experts that fit into neither VRAM nor RAM stay in the model file on the SSD. This brings them into RAM when one is needed, with the
// loader's own code, so the bytes are the same. The file is only ever read.
//
// Needed reads come first (`ask` with `first`), guessed reads (the experts a forecast named for a layer to come) go last. A needed
// expert whose pieces are still queued as guesses is promoted to the front (`promote`).
use crate::gguf::{Aligned, Gguf};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::sync::{Arc, Condvar, Mutex};

pub const THREADS: usize = 16;
/// Longest wait for the drive while the GPU waits too. Windows restarts the graphics driver after two seconds.
pub const PATIENCE: std::time::Duration = std::time::Duration::from_millis(1200);

/// Parts of experts to read: (expert, part).
#[derive(Default)]
pub struct Fetch { queue: Mutex<VecDeque<(u32, u8, u32)>>, wake: Condvar, pub bad: AtomicBool, pub count: AtomicU64 }
impl Fetch {
    /// `first`: before everything else that waits: a needed read. Otherwise a guess, queued by its deadline (the layer it is for:
    /// pieces of the nearest layer go first, so a flood of guesses for later ones does not hold them back).
    pub fn ask(&self, e: usize, parts: std::ops::Range<u8>, first: bool) {
        let dl = if first { 0 } else { e as u32 }; // needed reads first; guesses by their layer (expert numbers run by layer)
        self.insert(e, parts, first, dl);
    }
    fn insert(&self, e: usize, parts: std::ops::Range<u8>, first: bool, dl: u32) {
        let mut q = self.queue.lock().unwrap();
        if first {
            for p in parts { q.push_front((e as u32, p, 0)) }
        } else {
            // insert before the first entry of a later deadline
            let at = q.iter().position(|x| x.2 > dl).unwrap_or(q.len());
            for (k, p) in parts.enumerate() { q.insert(at + k, (e as u32, p, dl)); }
        }
        drop(q);
        self.count.fetch_add(1, Relaxed);
        self.wake.notify_all();
    }
    /// Reads still waiting in the queue.
    pub fn backlog(&self) -> usize { self.queue.lock().unwrap().len() }
    /// A needed expert whose pieces are still queued as guesses: they go before every other read.
    pub fn promote(&self, e: usize) {
        let e = e as u32;
        let mut q = self.queue.lock().unwrap();
        if q.len() <= 1 || !q.iter().any(|x| x.0 == e) { return; }
        let mut mine = VecDeque::new();
        let mut keep: VecDeque<_> = q.drain(..).filter(|x| if x.0 == e { mine.push_back(*x); false } else { true }).collect();
        while let Some(mut x) = mine.pop_back() { x.2 = 0; keep.push_front(x); }
        *q = keep;
    }
    fn next(&self) -> (u32, u8) {
        let mut q = self.queue.lock().unwrap();
        loop { if let Some(x) = q.pop_front() { return (x.0, x.1); } q = self.wake.wait(q).unwrap(); }
    }
    /// `read` loads one part of one expert.
    pub fn start(self: &Arc<Self>, g: &Gguf, read: Arc<dyn Fn(&Gguf, usize, usize, &mut Aligned) -> Result<(), String> + Send + Sync>) -> Result<(), String> {
        for i in 0..THREADS {
            let (me, g, read) = (self.clone(), g.twin()?, read.clone());
            std::thread::Builder::new().name(format!("experts from the SSD {i}")).spawn(move || {
                let mut buf = Aligned::new();
                loop {
                    let (e, p) = me.next();
                    let mut tries = 0;
                    while let Err(x) = read(&g, e as usize, p as usize, &mut buf) {
                        tries += 1;
                        if tries == 4 { eprintln!("  expert {e} from the SSD: {x}"); me.bad.store(true, Release); break; }
                        std::thread::sleep(std::time::Duration::from_millis(20));
                    }
                }
            }).map_err(|e| e.to_string())?;
        }
        Ok(())
    }
}
