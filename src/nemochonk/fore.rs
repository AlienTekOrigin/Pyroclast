//! Writing: a second queue that reads the weights of the next launches while the first one calculates.
//!
//! A pass is a chain of some 350 launches, and each waits for the one before it. Most are short, and while they run nobody reads from VRAM: with
//! three tokens a pass it is busy for less than half of the time. But which matrices come next never changes. So beside every pass runs one launch,
//! `d_fore`, that reads them into the Infinity Cache, each while the pass is at something that needs little from VRAM. The same with the routed
//! experts: which ones they are is known long before the projection beside the router is done. Nothing uses what it reads, so the numbers of a pass
//! cannot change. It is the idea of `d_merge_ahead` (#73, by CodeXTF2), which reads one matrix while a pass waits for the CPU, for the whole pass.
use crate::hip::{self, Kernel, Ptr, Stream};
use std::sync::OnceLock;

/// Waves that read. From 16 to 32 it is the same, with 96 nothing is gained any more.
const WAVES: u32 = 32;
/// Bytes of a round of one wave: 32 threads with 8 lines of 64 bytes. ROUND in `d_fore`.
const ROUND: usize = 32 * 8 * 64;
/// Values of `tell` per pass: four per block. 0: it begins, 1: its experts are chosen, 2: its mixer begins, 3: its second half begins.
const STAGES: u32 = 256;
pub const fn stage(block: usize, part: usize) -> u32 { (block * 4 + part) as u32 }
/// In place of an address: the first matrices of the experts that were chosen, and those columns of their second ones whose input is not zero.
pub const FIRST: Ptr = 0;
pub const SECOND: Ptr = 2;

/// `rounds` rounds from `at` on, to be read from stage `open` on until the pass is at `close`.
#[repr(C)] #[derive(Clone, Copy)] pub struct Item { at: Ptr, rounds: u32, open: u16, close: u16 }
impl Item { pub fn new(at: Ptr, bytes: usize, open: u32, close: u32) -> Item { Item { at, rounds: (bytes / ROUND) as u32, open: open as u16, close: close as u16 } } }
#[repr(C)] #[derive(Clone, Copy)] struct Args { items: Ptr, tell: Ptr, route: Ptr, arena: Ptr, ey: Ptr, base: u32, n: u32, groups: u32, batch: u32 }

pub struct Fore { stream: Stream, tell: Ptr, pass: (Ptr, u32), guess: (Ptr, u32) }
static FORE: OnceLock<Option<Fore>> = OnceLock::new();
/// The queue, made when a pass asks for it first. `lists`: what it reads in a pass and beside a guess of the draft head; None: not with this card or file.
pub fn get(lists: impl FnOnce() -> Option<(Vec<Item>, Vec<Item>)>) -> Option<&'static Fore> {
    FORE.get_or_init(|| {
        // measured on Linux only; PYROCLAST_FORE=1 turns it on elsewhere, 0 off
        if !std::env::var("PYROCLAST_FORE").map_or(cfg!(target_os = "linux"), |v| v != "0") { return None; }
        let (pass, guess) = lists()?;
        let (stream, tell) = (Stream::new(), hip::malloc(256));
        stream.zero(tell, 256);
        let up = |v: &[Item]| {
            if v.is_empty() { return (0, 0); }
            let p = hip::malloc(std::mem::size_of_val(v));
            stream.copy_h2d(p, v.as_ptr() as _, std::mem::size_of_val(v));
            (p, v.len() as u32)
        };
        let (pass, guess) = (up(&pass), up(&guess));
        stream.sync();
        Some(Fore { stream, tell, pass, guess })
    }).as_ref()
}
pub fn now() -> Option<&'static Fore> { FORE.get()?.as_ref() }
impl Fore {
    fn launch(&self, k: Kernel, a: Args) { self.stream.launch(k, (WAVES, 1), 32, &a); }
    /// Before the launches of pass `step` over `batch` tokens. Returns where they tell how far they are, and what to add to a stage.
    pub fn start(&self, k: Kernel, step: u32, route: Ptr, arena: Ptr, ey: Ptr, batch: usize) -> (Ptr, u32) {
        let base = step.wrapping_add(1).wrapping_mul(STAGES);
        self.launch(k, Args { items: self.pass.0, tell: self.tell, route, arena, ey, base, n: self.pass.1, groups: WAVES, batch: batch as u32 });
        (self.tell, base)
    }
    /// Beside one guess of the draft head: reads its matrices once, in the order it needs them, with nothing to wait for.
    pub fn guess(&self, k: Kernel) {
        // the word at 128 of `tell` stays 0: every item is open
        if self.guess.1 > 0 { self.launch(k, Args { items: self.guess.0, tell: self.tell + 128, route: 0, arena: 0, ey: 0, base: 0, n: self.guess.1, groups: WAVES, batch: 0 }); }
    }
}
