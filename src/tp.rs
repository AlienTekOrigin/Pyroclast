//! M1d: serving the two-rank EP engine — one persistent worker thread per rank behind the single
//! `Engine` the server drives.
//!
//! The rank engines of M1a–M1c (docs/NEMOCHONK_TP_PLAN.md) each belong to the thread that built them
//! and only produce correct logits when both run the same tokens in the same order. The server, in
//! contrast, drives one engine sequentially from a single thread. This module joins the two worlds:
//! `RankedEngine` is an `Engine` that owns two worker threads — one per rank — and turns every trait
//! call into a command on those threads.
//!
//! Why both ranks still run the whole `generate`: the per-block expert exchange carries only partial
//! sums and self-synchronises the two passes, and the sampling RNG is `uniform(seed, position)` —
//! deterministic — so two ranks fed the same tokens sample the same tokens without any token feedback
//! between them. M1c proved the two ranks' logits are bitwise equal (decode and prefill). The wrapper
//! still checks: every drawn token is sent to this thread, the two are compared, and only then is the
//! server's `f` called once; the same keep/drop decision goes back to both ranks, so both engines stop
//! on the same token. A mismatch panics — the process aborts (`panic = "abort"`) and the VRAM leaves
//! with it. A rank worker dying mid-pass leaves its peer's fin kernel spinning (by design): kill the
//! process, which is what a panic here does.
//!
//! Commands that only set state (split_at, passing, set_pictures, sources, set_cancel, ...) are
//! fire-and-forget: each worker's channel is FIFO, so the server's call order is preserved per rank.
//! Commands that answer (prepare, switch_to, open_eyes, stats, generate, reset, prefill) block until
//! BOTH ranks replied; rank 0's answer is the server's, except generate, where the handshake IS the
//! point — and rank 0's final `Rules` travels back, so the server's redrawn count stays real.
//!
//! Known limits, all recorded in the plan:
//! - serve only. chat/bench drive the engine through feed/prefill_logits/times/tokens, which a rank
//!   cannot answer across threads (the callbacks are not Send); `--tp 2`/`--ep 2` are rejected
//!   elsewhere (main.rs `distributed_model_option`).
//! - `stats()` reports rank 0 alone: its cold/lookups cover rank 0's experts only. Cosmetic.
//! - `opt()`/`times()`/`tokens()` are this thread's own; the engines' live ones stay in the workers.
//! - pictures: rank 0 has the only picture reader and reads for both; an optional MTP head is replicated on both ranks.
//! - `vram_experts` reports the sum at startup; later cache swaps can change it.

use crate::grammar::Rules;
use crate::picture::Picture;
use crate::run::{Engine as EngineTrait, Kv, Options, Pen, Sampling, Stats, Told};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Everything a rank worker needs, as plain data: `Options` is not shared and holds the engine's live
/// state, so each worker builds its own from this. Follows the ep-smoke recipe exactly: no profile
/// file (both ranks would write the same path), no kv spill (the rank-local exchange is not
/// spill-aware).
#[derive(Clone)]
pub struct Config {
    /// Snapshot before either worker allocates: both must plan identical chunk sizes.
    pub ram: Option<usize>,
    pub draft: Option<PathBuf>,
    pub ssd: Option<bool>,
    pub cpu_pace: Option<(f64, f64)>,
    pub prefill_cpu_cost: f64,
    pub prefill_cpu_cost_1k: Option<f64>,
    pub chunk: usize,
    pub reserve: f64,
    pub card: usize,
    pub threads: usize,
    pub ctx: usize,
    pub swaps: usize,
    pub belt: Option<usize>,
    pub guess: usize,
    pub copy: usize,
    pub bar: f32,
    pub memory: f32,
    pub kv: Kv,
    pub checkpoints: usize,
    pub park: usize,
    pub ctx_asked: bool,
    pub slots: usize,
}

/// What the main thread keeps of a rank after its build. Rank 0's numbers answer for the pair.
struct Built {
    vram_experts: usize,
    all_experts: usize,
    max_ctx: usize,
    pcie: f64,
    vram_bytes: usize,
    width: usize,
    slots: usize,
    room: usize,
    /// Rank 0's real options; `opt()` hands these out.
    opt: Options,
}

/// A command from the server thread to one rank worker. The reply senders make the answering
/// commands blocking; the rest are fire-and-forget on the worker's FIFO channel.
enum Command {
    SetCancel(Arc<AtomicBool>),
    /// With which of them still have to be read, as the server thread saw it: the ranks must not look for themselves.
    SetPictures(Vec<(usize, Arc<Picture>)>, Vec<bool>),
    SetUsual(Range<u32>),
    SetMemory(f32),
    Sources(Vec<Vec<u32>>),
    SplitAt(usize),
    Passing(usize),
    /// Both ranks must have finished before the caller returns: reset zeroes the exchange flags,
    /// which a peer's last fin kernel may still read.
    Reset(Sender<()>),
    Prefill { ids: Vec<u32>, done: Sender<()> },
    Prepare { ids: Vec<u32>, reply: Sender<(usize, usize)> },
    SwitchTo { ids: Vec<u32>, reply: Sender<bool> },
    OpenEyes { file: Option<PathBuf>, pictures: Vec<(usize, Arc<Picture>)>, reply: Sender<Result<(), String>> },
    Stats(Sender<Stats>),
    // several chats at once
    AgreeOn(usize),
    /// The replies also say how many tokens of its chat the present slot has.
    Seat { ids: Vec<u32>, pictures: Vec<(usize, Arc<Picture>)>, busy: Vec<usize>, reply: Sender<(Option<(usize, bool)>, usize)> },
    Settle { busy: Vec<usize>, reply: Sender<Vec<usize>> },
    Select { slot: usize, reply: Sender<usize> },
    Read { ids: Vec<u32>, most: usize, reply: Sender<((usize, usize, bool), usize)> },
    Begin { first: u32, max: usize, sp: Sampling },
    /// `pause`: as the server had it when the answers went on. Later changes come with the replies, so that both ranks see them at the same token.
    Write { pens: Vec<(usize, Option<Rules>)>, pause: bool, events: Sender<Put>, keep: Receiver<(bool, bool)> },
    Finish { slot: usize, reply: Sender<Told> },
    Generate { first: u32, max: usize, sp: Sampling, rules: Option<Rules>, events: Sender<Event>, keep: Receiver<bool> },
}

/// The same for `write`, where several answers go on: which of them the token is for. At the end, of each answer: whether it is over, and its rules.
enum Put { Token(usize, u32), Done(Vec<(bool, Option<Rules>)>) }

/// One rank's half of the `generate` handshake.
enum Event {
    /// A drawn token, before the server's `f` decides; the worker waits for the keep decision.
    Token(u32),
    /// The pass ended; the rank's final grammar state comes back so the server's redrawn count is real.
    Done(Option<Rules>),
}

struct Worker {
    cmd: Sender<Command>,
    /// Held, never joined: the engine lives for the whole process and must be driven from the
    /// thread that built it.
    #[allow(dead_code)]
    join: JoinHandle<()>,
}

/// Whether two ranks can run this file.
pub fn supports(g: &crate::gguf::Gguf, family: crate::tok::Family) -> bool {
    family == crate::tok::Family::Tekken || family == crate::tok::Family::Qwen && crate::is_next(g)
}

/// One rank's engine for NemoChonk or Qwen3.8-Flash-Next. `opt.ram` is what both may take together: each gets half of it,
/// less its dense weights in RAM.
pub fn engine(g: &crate::gguf::Gguf, draft: Option<&crate::gguf::Gguf>, mut opt: Options, rank: usize, device: i32) -> Result<Box<dyn EngineTrait>, String> {
    let mut share = |host: usize| opt.ram = opt.ram.map(|n| (n / 2).saturating_sub(host));
    if crate::is_next(g) {
        // The n-gram table (36 GiB) stays on the SSD: two halves of the experts leave no room for it.
        let rows = crate::flash::model::Model::table(g)?;
        if !rows.fast() { return Err(format!("the drive with the model is too slow for its word table: {:.0} thousand reads per second", rows.speed / 1000.0)); }
        let (draft, sketch) = match draft { Some(d) if crate::flash::sketch::is(d) => (None, Some(d)), d => (d, None) };
        let mut m = crate::flash::model::Model::load_rank(g, draft, 16, Some(rows), device)?;
        if let Some(d) = sketch {
            if !m.head.q8() { return Err("this draft model needs the model's output head in 8 bits".into()); }
            let s = crate::flash::sketch::Sketch::load(d, crate::flash::engine::WIDEST, Some(device))?;
            m.vram += s.vram;
            m.host += s.host;
            m.sketch = Some(s);
        }
        if let Some(b) = crate::hip::BIG.get() { m.vram += crate::hip::Big::bytes(b.slot); }
        if let Some(r) = crate::hip::ROWS.get() { m.vram += r.bytes; }
        share(m.host);
        return Ok(Box::new(crate::flash::engine::Engine::new_rank(m, opt, &|m, n, d, k| m.load_experts_rank(g, draft, 16, rank, device, n, d, k), rank, device)?));
    }
    let mut m = crate::nemochonk::model::Model::load_rank(g, draft, 16, rank, device)?;
    if let Some(r) = crate::hip::ROWS.get() { m.vram += r.bytes; }
    share(m.host);
    Ok(Box::new(crate::nemochonk::engine::Engine::new_rank(m, opt, &|m, n, d, k| m.load_experts_rank(g, draft, 16, rank, device, n, d, k), rank, device)?))
}

/// Builds one rank engine on its device, exactly as ep-smoke does: this thread opens the file, loads
/// the replicated weights, and `new_rank` binds the device and registers the exchange mailbox. The
/// real `Options` come back beside the engine so `opt()` can answer with them.
fn build(rank: usize, device: i32, cfg: &Config, dir: &Path, usual: Range<u32>) -> Result<(Box<dyn EngineTrait>, Built), String> {
    eprintln!("rank {rank}: loading on device {device}");
    let g = crate::gguf::Gguf::open(dir)?;
    let dg = cfg.draft.as_deref().map(crate::gguf::Gguf::open_draft).transpose()?;
    let opt = Options {
        ssd: cfg.ssd, ram: cfg.ram, cpu_pace: cfg.cpu_pace, prefill_cpu_cost: cfg.prefill_cpu_cost, prefill_cpu_cost_1k: cfg.prefill_cpu_cost_1k,
        chunk: cfg.chunk, reserve: cfg.reserve, card: cfg.card, threads: cfg.threads, ctx: cfg.ctx, swaps: cfg.swaps,
        belt: cfg.belt, guess: cfg.guess, copy: cfg.copy, bar: cfg.bar, memory: cfg.memory,
        profile: None, kv: cfg.kv, kv_spill: 0, kv_window: 0, slots: cfg.slots,
        checkpoints: cfg.checkpoints, park: cfg.park, ctx_asked: cfg.ctx_asked,
    };
    let mut e = engine(&g, dg.as_ref(), opt, rank, device)?;
    let facade = e.opt().clone();
    e.set_usual(usual);
    // The numbers and the options clone are read before the engine moves into the pair.
    let info = Built { vram_experts: e.vram_experts(), all_experts: e.all_experts(), max_ctx: e.max_ctx(), pcie: e.pcie(), vram_bytes: e.vram_bytes(), width: e.width(), slots: e.slots(), room: e.room_for_all(), opt: facade };
    Ok((e, info))
}

/// One rank for the whole process: build on this thread, then serve commands on it.
fn worker(rank: usize, device: i32, cfg: Config, dir: PathBuf, usual: Range<u32>, built: Sender<(usize, Result<Built, String>)>, cmds: Receiver<Command>) {
    let (mut engine, info) = match build(rank, device, &cfg, &dir, usual) {
        Ok(b) => b,
        Err(e) => { let _ = built.send((rank, Err(e))); return; }
    };
    // The peer's mailbox exists only once both builds reported, and generate self-synchronises the
    // passes from there; nothing else is needed before the first command.
    if built.send((rank, Ok(info))).is_err() { return; } // the main thread is gone
    let pause = Arc::new(AtomicBool::new(false)); // this rank's own, see Command::Write
    if engine.slots() > 1 { engine.set_pause(pause.clone()); }
    for cmd in cmds {
        match cmd {
            Command::AgreeOn(room) => engine.agree_on(room),
            Command::Seat { ids, pictures, busy, reply } => { let r = engine.seat(&ids, &pictures, &busy); let _ = reply.send((r, engine.tokens().len())); }
            Command::Settle { busy, reply } => { let _ = reply.send(engine.settle(&busy)); }
            Command::Select { slot, reply } => { engine.select(slot); let _ = reply.send(engine.tokens().len()); }
            Command::Read { ids, most, reply } => { let r = engine.read(&ids, most); let _ = reply.send((r, engine.tokens().len())); }
            Command::Begin { first, max, sp } => engine.begin(first, max, &sp),
            Command::Finish { slot, reply } => { let _ = reply.send(engine.finish(slot)); }
            Command::Write { pens: mut all, pause: now, events, keep } => {
                pause.store(now, SeqCst);
                let slots: Vec<usize> = all.iter().map(|x| x.0).collect();
                let mut takers: Vec<_> = (0..all.len()).map(|i| {
                    let (events, keep, pause) = (&events, &keep, &pause);
                    move |tok: u32| -> bool {
                        if events.send(Put::Token(i, tok)).is_err() { return false; }
                        let (go, wait) = keep.recv().unwrap_or((false, true));
                        pause.store(wait, SeqCst);
                        go
                    }
                }).collect();
                let mut pens: Vec<Pen> = all.iter_mut().zip(&mut takers).map(|((slot, rules), f)| Pen { slot: *slot, rules: rules.as_mut(), f, over: false }).collect();
                engine.write(&mut pens);
                // `write` may have put them into another order
                let over: Vec<bool> = slots.iter().map(|s| pens.iter().any(|p| p.slot == *s && p.over)).collect();
                drop(pens);
                drop(takers);
                let _ = events.send(Put::Done(over.into_iter().zip(all).map(|(o, x)| (o, x.1)).collect()));
            }
            Command::SetCancel(c) => engine.set_cancel(c),
            Command::SetPictures(p, unread) => { engine.set_pictures(p); engine.set_unread(unread); }
            Command::SetUsual(u) => engine.set_usual(u),
            Command::SetMemory(m) => engine.set_memory(m),
            Command::Sources(s) => engine.sources(s),
            Command::SplitAt(p) => engine.split_at(p),
            Command::Passing(n) => engine.passing(n),
            Command::Reset(reply) => { engine.reset(); let _ = reply.send(()); }
            Command::Prefill { ids, done } => { engine.prefill(&ids); let _ = done.send(()); }
            Command::Prepare { ids, reply } => { let _ = reply.send(engine.prepare(&ids)); }
            Command::SwitchTo { ids, reply } => { let _ = reply.send(engine.switch_to(&ids)); }
            Command::OpenEyes { file, pictures, reply } => { let _ = reply.send(engine.open_eyes(file.as_deref(), &pictures)); }
            Command::Stats(reply) => { let _ = reply.send(engine.stats()); }
            Command::Generate { first, max, sp, mut rules, events, keep } => {
                // The same closure shape on both ranks: draw, hand the token over, wait for the
                // server's decision. If the server thread is gone, drawing stops.
                let mut f = |tok: u32| -> bool {
                    if events.send(Event::Token(tok)).is_err() { return false; }
                    keep.recv().unwrap_or(false)
                };
                engine.generate(first, max, &sp, rules.as_mut(), &mut f);
                let _ = events.send(Event::Done(rules));
            }
        }
    }
    // The command channel closed: nothing more will ever be asked of this rank. The process is
    // ending anyway; the engine and its VRAM leave with it.
}

/// So long may both ranks stand still before the process gives up. Between two signs of progress lies at most a chunk of a prompt, a
/// picture, or a conversation on its way from or to RAM: seconds.
const PATIENCE: Duration = Duration::from_secs(120);

/// A rank's answer. After a GPU fault HIP may never return, and the peer then waits for ever, in a kernel or for a picture. Neither can
/// be called back, so the process ends with a message instead of hanging without one.
fn recv<T>(rank: usize, what: &str, rx: &Receiver<T>) -> T {
    answer(rx, PATIENCE, crate::dist::ep_progress).unwrap_or_else(|e| match e {
        RecvTimeoutError::Disconnected => panic!("rank {rank}'s worker died while {what}"),
        RecvTimeoutError::Timeout => panic!("the two ranks have stood still for {} s while {what} (waiting for rank {rank}): did a GPU fault? The kernel log (dmesg) tells", PATIENCE.as_secs()),
    })
}
/// Waits as long as `progress` keeps changing, and `patience` longer.
fn answer<T, P: PartialEq>(rx: &Receiver<T>, patience: Duration, progress: impl Fn() -> P) -> Result<T, RecvTimeoutError> {
    let (mut last, mut since) = (None, Instant::now());
    loop {
        match rx.recv_timeout(patience / 60) { Err(RecvTimeoutError::Timeout) => {} r => return r }
        let now = Some(progress());
        if now != last { (last, since) = (now, Instant::now()); } else if since.elapsed() >= patience { return Err(RecvTimeoutError::Timeout); }
    }
}

pub struct RankedEngine {
    workers: [Worker; 2],
    built: Built,
    /// The engines' timing lives in the workers; the server never reads times(), and chat/bench are
    /// single-engine paths the guard keeps away from here.
    times: [f64; 6],
    /// As many entries as the present slot's chat has tokens: the server asks for their number only.
    present: Vec<u32>,
    pause: Arc<AtomicBool>,
}

impl RankedEngine {
    /// Builds both rank engines on their devices (one persistent thread each) and waits for both to
    /// report. Both reports are read before giving up — a rank that fails during its build only
    /// leaves its peer waiting, so each rank's own error must reach the log first (the M1b lesson).
    pub fn new(cfg: Config, dir: PathBuf, gpus: [i32; 2], usual: Range<u32>) -> Result<RankedEngine, String> {
        let (built_tx, built_rx) = channel();
        let mut workers: [Option<Worker>; 2] = [None, None];
        for r in 0..2 {
            let (cmd_tx, cmd_rx) = channel();
            // Cloned per iteration: the closure takes ownership, and the pair is built from the same config.
            let (cfg_r, dir_r, usual_r, built_r) = (cfg.clone(), dir.clone(), usual.clone(), built_tx.clone());
            let join = std::thread::Builder::new().name(format!("rank-{r}"))
                .spawn(move || worker(r, gpus[r], cfg_r, dir_r, usual_r, built_r, cmd_rx))
                .map_err(|e| format!("rank {r}: cannot start its worker thread: {e}"))?;
            workers[r] = Some(Worker { cmd: cmd_tx, join });
        }
        drop(built_tx);
        let mut reports: [Option<Result<Built, String>>; 2] = [None, None];
        for _ in 0..2 {
            let (r, res) = built_rx.recv().map_err(|_| "a rank worker died during its build".to_string())?;
            if r > 1 || reports[r].is_some() { return Err(format!("rank {r} reported its build twice")); }
            reports[r] = Some(res);
        }
        let mut failed = vec![];
        let mut out: [Option<Built>; 2] = [None, None];
        for (r, res) in reports.into_iter().enumerate() {
            match res {
                Some(Ok(b)) => out[r] = Some(b),
                Some(Err(e)) => failed.push(format!("rank {r} failed to build: {e}")),
                None => failed.push(format!("rank {r} never reported its build")),
            }
        }
        if !failed.is_empty() { return Err(failed.join("\n")); }
        let mut built = out[0].take().unwrap();
        let peer = out[1].take().unwrap();
        if built.max_ctx != peer.max_ctx || built.opt.chunk != peer.opt.chunk || built.opt.park != peer.opt.park {
            return Err("EP ranks disagree on context, chunk size or conversation cache budget".into());
        }
        if built.slots != peer.slots { return Err("EP ranks disagree on the number of slots".into()); }
        built.vram_experts += peer.vram_experts;
        built.room = built.room.min(peer.room);
        if built.slots > 1 {
            eprintln!("  up to {} chats at once, with {} tokens of context together", built.slots, built.room);
            for w in workers.iter().flatten() { let _ = w.cmd.send(Command::AgreeOn(built.room)); }
        }
        Ok(RankedEngine { workers: [workers[0].take().unwrap(), workers[1].take().unwrap()], built, times: [0.0; 6], present: vec![], pause: Arc::default() })
    }

    /// A command to both ranks, whose answers have to be the same.
    fn both<T: PartialEq + std::fmt::Debug>(&self, what: &str, c: impl Fn(Sender<T>) -> Command) -> T {
        let (a, b) = self.each(what, c);
        if a != b { panic!("the two ranks are out of step while {what}: {a:?} and {b:?}"); }
        a
    }
    fn each<T>(&self, what: &str, c: impl Fn(Sender<T>) -> Command) -> (T, T) {
        let (tx0, rx0) = channel();
        let (tx1, rx1) = channel();
        self.send(0, c(tx0));
        self.send(1, c(tx1));
        (recv(0, what, &rx0), recv(1, what, &rx1))
    }

    /// A command to one rank. If that worker is gone its peer's fin kernel would spin forever, so
    /// the process must not continue: panic ends it (`panic = "abort"`) and the VRAM leaves with it.
    fn send(&self, rank: usize, c: Command) {
        if self.workers[rank].cmd.send(c).is_err() {
            panic!("rank {rank}'s worker is gone; the two ranks can no longer run in step");
        }
    }
}

impl EngineTrait for RankedEngine {
    fn prepare(&mut self, ids: &[u32]) -> (usize, usize) {
        let (tx0, rx0) = channel();
        let (tx1, rx1) = channel();
        self.send(0, Command::Prepare { ids: ids.to_vec(), reply: tx0 });
        self.send(1, Command::Prepare { ids: ids.to_vec(), reply: tx1 });
        let r0 = recv(0, "preparing the pass", &rx0);
        let _ = recv(1, "preparing the pass", &rx1);
        // Both ranks plan the same pass over the same tokens; rank 0's answer is the server's.
        r0
    }

    fn generate(&mut self, first: u32, max: usize, sp: &Sampling, rules: Option<&mut Rules>, f: &mut dyn FnMut(u32) -> bool) {
        let local = rules.as_ref().map(|r| (*r).clone());
        let (ev0, ev0_rx) = channel();
        let (ev1, ev1_rx) = channel();
        let (keep0_tx, keep0_rx) = channel();
        let (keep1_tx, keep1_rx) = channel();
        self.send(0, Command::Generate { first, max, sp: *sp, rules: local.clone(), events: ev0, keep: keep0_rx });
        self.send(1, Command::Generate { first, max, sp: *sp, rules: local, events: ev1, keep: keep1_rx });
        let final0;
        loop {
            let e0 = recv(0, "generating", &ev0_rx);
            let e1 = recv(1, "generating", &ev1_rx);
            match (e0, e1) {
                (Event::Token(t0), Event::Token(t1)) => {
                    if t0 != t1 {
                        // M1c proved the ranks' logits bitwise-equal and the sampling RNG is
                        // deterministic from the seed; different tokens mean the exchange is no
                        // longer that — stop here, loudly.
                        panic!("the two ranks sampled different tokens ({t0} vs {t1}): the EP exchange is no longer deterministic");
                    }
                    let keep = f(t0);
                    // The same decision goes to both, so both engines stop on the same token:
                    // f is called on every drawn token, the last one included.
                    let _ = keep0_tx.send(keep);
                    let _ = keep1_tx.send(keep);
                }
                (Event::Token(_), Event::Done(_)) | (Event::Done(_), Event::Token(_)) => panic!("the two ranks ended the pass out of step"),
                (Event::Done(r0), Event::Done(r1)) => { final0 = r0; let _ = r1; break; }
            }
        }
        // Rank 0's grammar state is the server's: written back so the redrawn count in the log is real.
        if let (Some(r), Some(r0)) = (rules, final0) { *r = r0; }
    }

    fn feed(&mut self, _ids: &[u32], _n: usize, _logits: Option<&mut dyn FnMut(&[f32])>) {
        panic!("feed is a single-engine path: the two-rank server drives conversations through prepare and generate only");
    }

    fn prefill(&mut self, ids: &[u32]) {
        // No callback, so this one is safe to forward: both ranks prefill, both must finish.
        let (tx0, rx0) = channel();
        let (tx1, rx1) = channel();
        self.send(0, Command::Prefill { ids: ids.to_vec(), done: tx0 });
        self.send(1, Command::Prefill { ids: ids.to_vec(), done: tx1 });
        let _ = recv(0, "prefilling", &rx0);
        let _ = recv(1, "prefilling", &rx1);
    }

    fn prefill_logits(&mut self, _ids: &[u32], _from: usize, _f: &mut dyn FnMut(&[f32])) {
        panic!("prefill_logits is a single-engine path: the two-rank server drives conversations through prepare and generate only");
    }

    fn reset(&mut self) {
        // Symmetric by construction: both ranks get the command before anything else can overtake
        // it (their channels are FIFO), and both must finish — reset zeroes the exchange flags.
        let (tx0, rx0) = channel();
        let (tx1, rx1) = channel();
        self.send(0, Command::Reset(tx0));
        self.send(1, Command::Reset(tx1));
        let _ = recv(0, "resetting", &rx0);
        let _ = recv(1, "resetting", &rx1);
    }

    fn switch_to(&mut self, ids: &[u32]) -> bool {
        let (tx0, rx0) = channel();
        let (tx1, rx1) = channel();
        self.send(0, Command::SwitchTo { ids: ids.to_vec(), reply: tx0 });
        self.send(1, Command::SwitchTo { ids: ids.to_vec(), reply: tx1 });
        let r0 = recv(0, "switching conversations", &rx0);
        let r1 = recv(1, "switching conversations", &rx1);
        if r0 != r1 { eprintln!("  warning: the ranks disagree on restoring the conversation ({r0} vs {r1}); rank 0's stands"); }
        r0
    }

    fn split_at(&mut self, pos: usize) { self.send(0, Command::SplitAt(pos)); self.send(1, Command::SplitAt(pos)); }
    fn passing(&mut self, n: usize) { self.send(0, Command::Passing(n)); self.send(1, Command::Passing(n)); }

    fn open_eyes(&mut self, file: Option<&Path>, pictures: &[(usize, Arc<Picture>)]) -> Result<(), String> {
        let (tx0, rx0) = channel();
        let (tx1, rx1) = channel();
        self.send(0, Command::OpenEyes { file: file.map(|p| p.to_path_buf()), pictures: pictures.to_vec(), reply: tx0 });
        self.send(1, Command::OpenEyes { file: file.map(|p| p.to_path_buf()), pictures: pictures.to_vec(), reply: tx1 });
        let r0 = recv(0, "opening the picture reader", &rx0);
        let r1 = recv(1, "opening the picture reader", &rx1);
        match (r0, r1) {
            (Ok(()), Ok(())) => Ok(()),
            (Err(x), Err(y)) => Err(format!("{x}; rank 1 too: {y}")),
            (Err(x), Ok(())) => Err(x),
            (Ok(()), Err(y)) => Err(format!("rank 1: {y}")),
        }
    }

    fn set_pictures(&mut self, p: Vec<(usize, Arc<Picture>)>) {
        let unread: Vec<bool> = p.iter().map(|x| x.1.seen().is_none()).collect();
        self.send(0, Command::SetPictures(p.clone(), unread.clone())); self.send(1, Command::SetPictures(p, unread));
    }
    fn set_cancel(&mut self, c: Arc<AtomicBool>) { self.send(0, Command::SetCancel(c.clone())); self.send(1, Command::SetCancel(c)); }
    fn set_usual(&mut self, usual: Range<u32>) { self.send(0, Command::SetUsual(usual.clone())); self.send(1, Command::SetUsual(usual)); }
    fn set_memory(&mut self, tokens: f32) { self.send(0, Command::SetMemory(tokens)); self.send(1, Command::SetMemory(tokens)); }
    fn sources(&mut self, all: Vec<Vec<u32>>) { self.send(0, Command::Sources(all.clone())); self.send(1, Command::Sources(all)); }

    /// The conversation history lives in the engines. The server never reads tokens(); chat does —
    /// a single-engine path the guard keeps away from here.
    fn tokens(&self) -> &[u32] { &self.present }

    fn slots(&self) -> usize { self.built.slots }
    fn set_pause(&mut self, p: Arc<AtomicBool>) { self.pause = p; }
    fn seat(&mut self, ids: &[u32], pictures: &[(usize, Arc<Picture>)], busy: &[usize]) -> Option<(usize, bool)> {
        let (r, n) = self.both("finding a slot", |reply| Command::Seat { ids: ids.to_vec(), pictures: pictures.to_vec(), busy: busy.to_vec(), reply });
        self.present.resize(n, 0);
        r
    }
    fn settle(&mut self, busy: &[usize]) -> Vec<usize> { self.both("sharing out the context", |reply| Command::Settle { busy: busy.to_vec(), reply }) }
    fn select(&mut self, slot: usize) {
        let n = self.both("changing the slot", |reply| Command::Select { slot, reply });
        self.present.resize(n, 0);
    }
    fn read(&mut self, ids: &[u32], most: usize) -> (usize, usize, bool) {
        let (r, n) = self.both("reading a prompt", |reply| Command::Read { ids: ids.to_vec(), most, reply });
        self.present.resize(n, 0);
        r
    }
    fn begin(&mut self, first: u32, max: usize, sp: &Sampling) { for r in 0..2 { self.send(r, Command::Begin { first, max, sp: *sp }); } }
    fn finish(&mut self, slot: usize) -> Told { self.each("ending an answer", |reply| Command::Finish { slot, reply }).0 }
    fn write(&mut self, pens: &mut [Pen]) {
        let mut ends = vec![];
        for r in 0..2 {
            let ((events, put), (keep_tx, keep)) = (channel(), channel());
            let all = pens.iter().map(|p| (p.slot, p.rules.as_deref().cloned())).collect();
            ends.push((put, keep_tx, Command::Write { pens: all, pause: false, events, keep }, r));
        }
        let now = self.pause.load(SeqCst); // once for both
        let ends: Vec<_> = ends.into_iter().map(|(put, keep, mut c, r)| { if let Command::Write { pause, .. } = &mut c { *pause = now; } self.send(r, c); (put, keep) }).collect();
        loop {
            match (recv(0, "writing", &ends[0].0), recv(1, "writing", &ends[1].0)) {
                (Put::Token(i, t), Put::Token(j, u)) => {
                    if (i, t) != (j, u) { panic!("the two ranks sampled different tokens ({t} for answer {i}, {u} for answer {j}): the EP exchange is no longer deterministic"); }
                    let go = (pens[i].f)(t);
                    let said = (go, self.pause.load(SeqCst));
                    for e in &ends { let _ = e.1.send(said); }
                }
                (Put::Done(a), Put::Done(b)) => {
                    if a.iter().map(|x| x.0).ne(b.iter().map(|x| x.0)) { panic!("the two ranks disagree on which answers are over"); }
                    for (p, (over, rules)) in pens.iter_mut().zip(a) {
                        p.over = over;
                        if let (Some(r), Some(new)) = (p.rules.as_deref_mut(), rules) { *r = new; }
                    }
                    return;
                }
                _ => panic!("the two ranks ended the pass out of step"),
            }
        }
    }

    fn opt(&mut self) -> &mut Options { &mut self.built.opt }
    fn times(&mut self) -> &mut [f64; 6] { &mut self.times }

    fn stats(&self) -> Stats {
        // Rank 0 alone: its cold/lookups cover rank 0's experts only — the log's percentages are
        // then half the story. The server reads stats only between passes, so blocking is safe.
        let (tx, rx) = channel();
        self.send(0, Command::Stats(tx));
        recv(0, "reporting stats", &rx)
    }

    fn trust(&self) -> String {
        "two-rank expert parallel (experimental): the ranks' logits are bitwise equal and follow the single-GPU reference within tolerance (ep-smoke); every sampled token is compared across ranks before it is used".into()
    }

    fn pcie(&self) -> f64 { self.built.pcie }
    fn max_ctx(&self) -> usize { self.built.max_ctx }
    fn vram_bytes(&self) -> usize { self.built.vram_bytes }
    fn width(&self) -> usize { self.built.width }
    fn vram_experts(&self) -> usize { self.built.vram_experts }
    fn all_experts(&self) -> usize { self.built.all_experts }
    /// Expert look-ups per token: the engines' counters stay in the workers.
    fn lookups(&self) -> usize { 0 }
    /// Most tokens in one decode pass: the engines' counters stay in the workers.
    fn widest(&self) -> usize { 0 }

    fn verify_indexer(&mut self) -> Result<String, String> { Err("two-rank mode: the self-tests run on a single engine; use ./launch.sh ep-smoke for the pair".into()) }
    fn verify_sampler(&mut self) -> Result<String, String> { Err("two-rank mode: the self-tests run on a single engine; use ./launch.sh ep-smoke for the pair".into()) }
    fn verify_experts(&mut self) -> Result<String, String> { Err("two-rank mode: the self-tests run on a single engine; use ./launch.sh ep-smoke for the pair".into()) }
    fn profile(&mut self) { eprintln!("two-rank mode: no profile file — both ranks would write the same path"); }
    fn timeline(&mut self) { eprintln!("two-rank mode: no timeline — the engines' timestamps stay in their workers"); }
    fn share_test(&mut self) -> Result<String, String> { Err("two-rank mode: share-test needs a single engine".into()) }
}

/// True when `--tp 2` or `--ep 2` was given: the two-rank path.
pub fn requested(a: &crate::Args) -> bool {
    ["tp", "ep"].iter().any(|k| a.str(k) == Some("2"))
}

/// Builds the pair for `serve`: the mode's limits first (Tekken family only),
/// then the tokenizer on this thread — the servers' — and both rank engines on their own threads.
/// The options follow the ep-smoke recipe exactly (main.rs rank-build): half the RAM each, no
/// profile file, no kv spill. The tokenizer comes back for the server; the engines' copies of the
/// file stay inside their workers.
pub fn load(a: &crate::Args) -> Result<(RankedEngine, crate::tok::Tokenizer), String> {
    let t0 = std::time::Instant::now();
    let dir = crate::model_dir(a)?;
    let g = crate::gguf::Gguf::open(&dir)?;
    let tk = crate::tok::Tokenizer::load(&g)?;
    if !supports(&g, tk.family) {
        return Err("two ranks run Qwen3.8-Flash-Next and NemoChonk only; other models stay on one GPU".into());
    }
    let next = crate::is_next(&g);
    // The picture reader comes into RAM with the first picture. Its room is kept free from the start.
    if let Some(f) = crate::eyes_file(a) {
        let size = std::fs::metadata(&f).map_err(|e| format!("{}: {e}", f.display()))?.len() as usize;
        crate::store::KEEP_FREE.store(size, std::sync::atomic::Ordering::Relaxed);
        eprintln!("  pictures: read on {} for both ranks; {:.1} GiB of RAM kept free for the reader", if crate::picture::ON_CPU.load(std::sync::atomic::Ordering::Relaxed) { "the processor" } else { "device rank 0" }, size as f64 / (1u64 << 30) as f64);
    }
    let draft = a.str("draft").filter(|&d| d != "off").map(PathBuf::from);
    if let Some(path) = &draft { eprintln!("  drafts: the same guesses on both ranks from {}", path.display()); }
    let gpus = crate::dist::parse_indices(a.str("gpu").unwrap_or("0,1"))?;
    crate::cpu::choose(a.str("simd"))?;
    let (prefill_cpu_cost, prefill_cpu_cost_1k) = crate::prefill_cost(a)?;
    // whoever sets the cost by hand means it relative to the estimate itself
    let cpu_pace = ["prefill-cpu-cost", "prefill-cpu-cost-1k"].iter().any(|k| a.str(k).is_some()).then_some((1.0, 1.0));
    // Every device is initialised here; each rank binds its own inside Engine::new_rank, as ep-smoke does.
    crate::hip::init(None)?;
    let card = a.num("card", 1024.0f64)?.min(crate::hip::mem_info().1 as f64 / (1u64 << 30) as f64);
    let ssd = match a.str("ssd").unwrap_or("auto") { "auto" => None, "on" => Some(true), "off" => Some(false), x => return Err(format!("--ssd {x}: it is auto, on or off")) };
    let cfg = Config {
        ram: match a.str("ram") {
            Some(_) => Some((a.num("ram", 0.0f64)? * (1u64 << 30) as f64) as usize),
            // Flash-Next fills all it may have, chats set aside included, so other programs need more of a margin; its buffers for the
            // exchange of prompts (0.7 GiB) are not in the engine's own account.
            None => crate::win::free_ram().map(|n| n.saturating_sub(if next { 7 << 30 } else { 1 << 30 })),
        },
        draft,
        ssd, cpu_pace, prefill_cpu_cost, prefill_cpu_cost_1k,
        chunk: a.num("chunk", 16384usize)?.clamp(256, 16384).next_multiple_of(128),
        // the GiB each rank leaves its card for others: ep-smoke's proven default
        reserve: a.num("reserve", 4.0f64)?,
        card: (card * (1u64 << 30) as f64) as usize,
        // Each rank runs its own spinning expert pool. Budget physical cores per rank.
        threads: a.num("threads", if crate::cpu::cores().is_empty() { 8 } else { crate::cpu::cores().len() / 2 })?.clamp(1, 16),
        ctx: a.num("ctx", 524288usize)?,
        swaps: a.num("swaps", if next { 32usize } else { 16 })?,
        belt: a.str("belt").map(|_| a.num("belt", 1usize)).transpose()?,
        guess: a.num("guess", if next { 5usize } else { 3 })?,
        copy: a.num("copy", 7usize)?,
        // with a DFlash 2 draft model more tokens go into a pass
        bar: a.num("bar", if next { 0.45f32 } else { 0.35 })?,
        memory: a.num("memory", 160.0f32)?,
        kv: a.str("kv").map_or(Ok(Kv::F16), Kv::parse)?,
        checkpoints: a.num("checkpoints", 16usize)?,
        park: (a.num("park", 8.0f64)? * (1u64 << 30) as f64) as usize,
        ctx_asked: a.str("ctx").is_some(),
        slots: if next { 1 } else { a.num("slots", 1usize)?.clamp(1, crate::server::MOST_SLOTS) },
    };
    if next && a.num("slots", 1usize)? > 1 { eprintln!("  --slots: two ranks have several chats at once with NemoChonk only; one chat at a time"); }
    crate::hip::init_inbox(&gpus, if next { 7 } else { 15 })?; // Qwen 3.8: splitting the linear attention gained nothing (21.4 ms per pass both ways)
    if next {
        crate::hip::init_big(&gpus, cfg.chunk * crate::flash::sizes::H * 2)?;
        let (sizes, half) = crate::flash::engine::rows_sizes(cfg.chunk);
        crate::hip::init_rows(&gpus, sizes, half)?;
    }
    else { let (sizes, half) = crate::nemochonk::engine::rows_sizes(cfg.chunk); crate::hip::init_rows(&gpus, sizes, half)?; }
    let mut e = RankedEngine::new(cfg, dir, [gpus[0], gpus[1]], tk.usual())?;
    eprintln!("  ready after {:.1} s: two ranks on devices {} and {}, {} of {} target experts in VRAM, context up to {}, prompts in chunks of {}",
        t0.elapsed().as_secs_f32(), gpus[0], gpus[1], e.vram_experts(), e.all_experts(), e.max_ctx(), e.opt().chunk);
    Ok((e, tk))
}

#[cfg(test)]
mod tests {
    use super::*;
    const SHORT: Duration = Duration::from_millis(300);

    #[test] fn a_wait_without_progress_ends() {
        let (_tx, rx) = channel::<()>();
        let t = Instant::now();
        assert_eq!(answer(&rx, SHORT, || 0), Err(RecvTimeoutError::Timeout));
        assert!(t.elapsed() >= SHORT);
    }
    #[test] fn a_wait_with_progress_goes_on() {
        let (tx, rx) = channel();
        let t = Instant::now();
        std::thread::spawn(move || { std::thread::sleep(SHORT * 4); let _ = tx.send(7); });
        assert_eq!(answer(&rx, SHORT, || t.elapsed().as_millis() / 20), Ok(7));
    }
    #[test] fn a_dead_worker_is_told_apart() {
        let (tx, rx) = channel::<()>();
        drop(tx);
        assert_eq!(answer(&rx, SHORT, || 0), Err(RecvTimeoutError::Disconnected));
    }
}
