// The OpenAI-compatible HTTP server. One thread owns the engine and answers one request after another; every connection has
// its own thread that reads the request, builds the prompt and passes the answer on as it is written.
use crate::run::{Bias, Engine, Pen, Penalty, ProgressCallback, Sampling, Told};
use crate::grammar::{Rules, Words};
use crate::json::{q, J};
use crate::keep::{Ask, Keeper};
use crate::key::{Held, Key};
use crate::picture::{Album, Kind, Picture};
use crate::prompt::{self, Answer, Piece};
use crate::tok::{Family, Tokenizer};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::mpsc::{channel, sync_channel, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Name and kind of the model; programs that look for the engine know them.
fn model(sh: &Shared) -> (&str, &'static str) {
    (&sh.name, KINDS[sh.kind.load(SeqCst)].1)
}
fn model_details(sh: &Shared) -> String {
    let ctx = sh.ready.get().map_or(0, |x| x.1);
    let input = if sh.sees.load(SeqCst) { "[\"text\",\"image\"]" } else { "[\"text\"]" };
    format!("{{\"id\":{},\"object\":\"model\",\"created\":0,\"owned_by\":\"pyroclast\",\"context_length\":{ctx},\"max_model_len\":{ctx},\"meta\":{{\"n_ctx\":{ctx}}},\"architecture\":{{\"input_modalities\":{input},\"output_modalities\":[\"text\"]}}}}", q(model(sh).0))
}
const KINDS: [(Family, &str); 6] = [(Family::Tekken, "nemochonk"), (Family::Qwen, "qwen4"), (Family::Muse, "muse"), (Family::DeepSeek, "deepseek"), (Family::Gemma, "gemma"), (Family::Hy4, "hy4")];
fn kind(f: Family) -> usize { KINDS.iter().position(|k| k.0 == f).unwrap() }
const MAX_BODY: usize = 256 << 20;
const MAX_CONNECTIONS: usize = 64;

/// The most chats at once (--slots).
pub const MOST_SLOTS: usize = 16;
/// What a slot is doing, for those who watch (/stats): one of DOING, the prompt's tokens, how many of them are known, and those written;
/// `had`: how many were known from before, `ms`: how long the others have taken so far.
#[derive(Default)]
struct Lane { doing: AtomicUsize, prompt: AtomicUsize, read: AtomicUsize, written: AtomicUsize, had: AtomicUsize, ms: AtomicUsize }
const DOING: [&str; 4] = ["idle", "reading", "writing", "waiting"];
const IDLE: usize = 0;
const READS: usize = 1;
const WRITES: usize = 2;
const WAITS: usize = 3;
/// How words are drawn if a request does not say: --temp and --top-p, or None for what suits the model.
#[derive(Clone, Copy, Default)]
pub struct Drawn { pub temp: Option<f64>, pub top_p: Option<f64> }
/// What the connections know about the engine.
pub struct Shared {
    drawn: Drawn,
    ready: OnceLock<(Arc<Tokenizer>, usize)>, // tokenizer and longest context, once the model is loaded
    vram_experts: AtomicUsize,
    all_experts: AtomicUsize,
    active: AtomicUsize,
    decoding: AtomicUsize,
    reading: AtomicUsize,
    slots: AtomicUsize,
    lanes: [Lane; MOST_SLOTS],
    front: AtomicUsize, // the slot whose prompt is being read, or was last
    tokens: AtomicU64,
    read_tokens: AtomicU64,
    read_us: AtomicU64,
    wrote_tokens: AtomicU64,
    wrote_us: AtomicU64,
    cached: AtomicU64,
    just_read: AtomicU64,
    just_wrote: AtomicU64,
    last: Mutex<String>,
    read: Mutex<(u64, f64)>, // tokens read and the milliseconds that took, counted after every portion of a prompt
    connections: Arc<Seats>,
    serial: AtomicU64,
    memory: Mutex<prompt::Memory>,
    storage: Mutex<[usize; 3]>,
    time_per_token: Mutex<Option<[f64; 5]>>, // of the last answer, in ms: all of it, then `Stats::time`
    /// Of all answers since the start: tokens, milliseconds, `Stats::time` in milliseconds, passes, experts looked up, those not on the card;
    /// bytes read from RAM by the processor, sent to the card while writing and for prompts, and come from the card while writing and for
    /// prompts; and guesses. Then the bytes to and from the card at the last look.
    work: Mutex<([f64; 15], [u64; 2])>,
    paths: Mutex<[f64; 2]>, // `Engine::paths`
    sees: AtomicBool, // there is a picture reader
    kind: AtomicUsize, // which of KINDS
    /// the model's name, with its quantization
    name: String,
    album: Album,
    words: OnceLock<Arc<Words>>,
    asks: Mutex<Vec<Ask>>, // chats to save to files or to bring back from there
    files: AtomicBool,     // whether that is possible (--slot-save-path)
    https_host: Option<String>, // automatically discovered Tailscale Serve name
    hosts: Vec<String>, // names besides this PC's own that requests may carry
    ports: Vec<u16>,
    open: AtomicBool,        // whether devices other than this PC may use the server
    lan: Option<Mutex<Lan>>, // the doors to the network, which the page opens and closes; None: --bind has decided
    key: Held, // --api-key, or the one saved on the page
    system_append: OnceLock<String>, // optional text appended to the leading system prompt (--system-append)
}
impl Shared {
    fn new(name: String, kind: usize, hosts: Vec<String>, https_host: Option<String>, ports: Vec<u16>, open: bool, drawn: Drawn) -> Shared {
        Shared { drawn, ready: OnceLock::new(), vram_experts: AtomicUsize::new(0), all_experts: AtomicUsize::new(0), active: AtomicUsize::new(0), decoding: AtomicUsize::new(0), reading: AtomicUsize::new(0), slots: AtomicUsize::new(1), lanes: Default::default(), front: AtomicUsize::new(0), tokens: AtomicU64::new(0), read_tokens: AtomicU64::new(0), read_us: AtomicU64::new(0), wrote_tokens: AtomicU64::new(0), wrote_us: AtomicU64::new(0), cached: AtomicU64::new(0), just_read: AtomicU64::new(0), just_wrote: AtomicU64::new(0), last: Mutex::new("null".into()), read: Mutex::default(), connections: Default::default(), serial: AtomicU64::new(1), memory: Mutex::default(), sees: AtomicBool::new(false), kind: AtomicUsize::new(kind), name, album: Album::default(), words: OnceLock::new(), asks: Mutex::default(), files: AtomicBool::new(false), hosts, https_host, ports, open: AtomicBool::new(open), lan: (!open).then(Mutex::default), key: Held::default(), storage: Mutex::default(), time_per_token: Mutex::default(), work: Mutex::default(), paths: Mutex::default(), system_append: OnceLock::new() }
    }
    fn timing(&self, elapsed: f64, before: crate::run::Stats, after: crate::run::Stats, tokens: u64) {
        if tokens == 0 { return; }
        // The parts are measured, not what is left of the whole: what they lack is the start and the end of the answer.
        let more = |a: u64, b: u64| a.saturating_sub(b) as f64;
        let part = |i: usize| more(after.time[i], before.time[i]) / 1e6;
        let mut work = self.work.lock().unwrap();
        let new = [tokens as f64, elapsed * 1000.0, part(0), part(1), part(2), part(3), more(after.passes, before.passes), more(after.lookups, before.lookups), more(after.cold, before.cold), more(after.bytes[0], before.bytes[0]), more(after.bytes[1], before.bytes[1]), more(before.bytes[1], work.1[0]),
            more(after.bytes[2], before.bytes[2]), more(before.bytes[2], work.1[1]), more(after.guesses, before.guesses)];
        *self.time_per_token.lock().unwrap() = Some(std::array::from_fn(|i| new[1 + i] / tokens as f64));
        for (sum, x) in work.0.iter_mut().zip(new) { *sum += x; }
        work.1 = [after.bytes[1], after.bytes[2]];
    }
    /// The slots as JSON; none with one slot, where the other numbers say it all.
    fn agents(&self) -> String {
        let n = self.slots.load(SeqCst);
        (0..if n > 1 { n } else { 0 }).map(|i| { let l = &self.lanes[i]; format!("{{\"slot\":{i},\"state\":\"{}\",\"prompt\":{},\"read\":{},\"written\":{}}}", DOING[l.doing.load(SeqCst)], l.prompt.load(SeqCst), l.read.load(SeqCst), l.written.load(SeqCst)) }).collect::<Vec<_>>().join(",")
    }
    /// How far the prompt is that is being read: tokens that are known, all, those known from before, and milliseconds so far.
    fn prompt(&self) -> String {
        let l = &self.lanes[self.front.load(SeqCst)];
        if l.doing.load(SeqCst) != READS { return "null".into(); }
        format!("[{},{},{},{}]", l.read.load(SeqCst), l.prompt.load(SeqCst), l.had.load(SeqCst), l.ms.load(SeqCst))
    }
    /// Tokens of the chat that is being answered, or was last: prompt and answer so far. With several slots that of the longest chat.
    fn chat(&self) -> usize { self.lanes.iter().take(self.slots.load(SeqCst)).map(|l| l.prompt.load(SeqCst) + l.written.load(SeqCst)).max().unwrap_or(0) }
    /// A prompt gets a slot. What of it is known already turns out when it is read.
    fn takes(&self, slot: usize, prompt: usize) {
        let l = &self.lanes[slot];
        for (x, n) in [(&l.prompt, prompt), (&l.read, 0), (&l.had, 0), (&l.ms, 0), (&l.written, 0), (&l.doing, READS)] { x.store(n, SeqCst); }
    }
    fn did_read(&self, tokens: usize, ms: f64) { let mut r = self.read.lock().unwrap(); (r.0, r.1) = (r.0 + tokens as u64, r.1 + ms); }
    /// Requests that wait for a slot.
    fn queued(&self) -> usize {
        let run = if self.slots.load(SeqCst) > 1 { self.reading.load(SeqCst) + self.decoding.load(SeqCst) } else { 1 };
        self.active.load(SeqCst).saturating_sub(run)
    }
}
struct Job { day: Option<crate::muse::chat::Day>, seen: usize, begun: Vec<u32>, schemas: Vec<(String, J)>, ids: Vec<u32>, base: usize, start: prompt::Start, stops: Vec<String>, one_call: bool, tools: Vec<String>, max: usize, sp: Sampling, rules: Option<Rules>, pictures: Vec<(usize, Arc<Picture>)>, to: Sender<Event>, cancel: Arc<AtomicBool>, return_progress: bool }
#[derive(Clone, Copy)]
struct Progress { total: usize, cache: usize, processed: usize, time_ms: f64 }
enum Event { Piece(Piece), Progress(Progress), Done(Report), Failed(String) }
fn send_progress(to: &Sender<Event>, total: usize, time_ms: f64, cache: usize, processed: usize) {
    let _ = to.send(Event::Progress(Progress { total, cache, processed: processed.min(total), time_ms }));
}
/// Those who asked for it hear of a prompt no more often than this.
const NEWS: std::time::Duration = std::time::Duration::from_millis(100);
/// Follows a prompt for /stats, and for the client if it wants that (`to`). `before`: milliseconds its earlier portions took.
/// /stats and the page also get estimates, so that their bar moves within a chunk; the client only gets what is really read.
/// The client receives accumulated processing time, excluding queueing and pauses between portions.
/// `started` is the start of this processing portion.
fn progress_callback(sh: Arc<Shared>, slot: usize, to: Option<Sender<Event>>, total: usize, mut cache: Option<usize>, before: f64, started: Instant) -> ProgressCallback {
    let mut told = None::<Instant>;
    sh.front.store(slot, SeqCst);
    Box::new(move |c, processed, sure| {
        let cache = *cache.get_or_insert(c);
        let l = &sh.lanes[slot];
        let elapsed = before + started.elapsed().as_secs_f64() * 1000.0;
        l.had.store(cache, SeqCst);
        l.ms.store(elapsed as usize, SeqCst);
        l.read.store(processed.min(total), SeqCst);
        if let Some(to) = to.as_ref().filter(|_| sure && told.is_none_or(|t| t.elapsed() >= NEWS)) { told = Some(Instant::now()); send_progress(to, total, elapsed, cache, processed); }
    })
}
#[derive(Clone)]
/// drafted/accepted: tokens guessed ahead and kept (MTP head and repeated text together), llama.cpp's draft_n / draft_n_accepted.
/// experts/there: experts the answer needed while it was written, and how many of them were in VRAM.
struct Report { finish: &'static str, prompt: usize, cached: usize, written: usize, thought: usize, drafted: usize, accepted: usize, experts: u64, there: u64, read_ms: f64, write_ms: f64 }
impl Report {
    fn usage(&self) -> String {
        format!("{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}}}}", self.prompt, self.written, self.prompt + self.written, self.cached)
    }
    fn timings(&self) -> String {
        let rate = |n: usize, ms: f64| if ms > 0.0 { n as f64 / ms * 1000.0 } else { 0.0 };
        let read = self.prompt - self.cached;
        format!("{{\"cache_n\":{},\"prompt_n\":{read},\"prompt_ms\":{:.1},\"prompt_per_second\":{:.1},\"predicted_n\":{},\"predicted_ms\":{:.1},\"predicted_per_second\":{:.1},\"draft_n\":{},\"draft_n_accepted\":{},\"expert_n\":{},\"expert_n_vram\":{},\"thought_n\":{}}}",
            self.cached, self.read_ms, rate(read, self.read_ms), self.written, self.write_ms, rate(self.written.saturating_sub(1), self.write_ms), self.drafted, self.accepted, self.experts, self.there, self.thought)
    }
}

/// What the server does besides answering. `turns`: how prompts and answers share the time with --slots. `keeper`: chats on the SSD. `progress`: how often it says how fast it is.
pub struct Extras { pub turns: Turns, pub keeper: Option<Keeper>, pub files: bool, pub progress: Option<Duration>, pub system_append: Option<String> }
/// While a prompt is read in portions, the others write on in between (--turns). Today's way favours the prompt.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Turns { Reading, Even, Writing }
impl Turns {
    pub fn parse(s: &str) -> Result<Turns, String> { match s { "reading" => Ok(Turns::Reading), "even" => Ok(Turns::Even), "writing" => Ok(Turns::Writing), _ => Err(format!("--turns: '{s}' is none of reading, even, writing")) } }
    /// How long the answers go on after a portion that took `ms`.
    fn writes(self, ms: f64) -> Duration { WRITING.max(Duration::from_secs_f64(ms / 1e3 * match self { Turns::Reading => 0.0, Turns::Even => 1.0, Turns::Writing => 2.0 })) }
}

/// Counts one up for as long as it lives.
struct Count<'a>(&'a AtomicUsize);
impl<'a> Count<'a> { fn new(c: &'a AtomicUsize) -> Count<'a> { c.fetch_add(1, SeqCst); Count(c) } }
impl Drop for Count<'_> { fn drop(&mut self) { self.0.fetch_sub(1, SeqCst); } }

/// The address of --bind. By default this PC only: nothing is reachable from the network. --bind and --lan lift that. `can`: what others can do there then.
pub fn address(bind: &str, can: &str, key: bool) -> Result<std::net::IpAddr, String> {
    let ip = bind.parse::<std::net::IpAddr>().map_err(|_| format!("--bind {bind}: this is not an IP address"))?;
    if !ip.is_loopback() { eprintln!("  warning: --bind {ip}: every device that reaches this address{}", others(can, key)); }
    Ok(ip)
}
/// What those in the network can do, and what stands in their way.
pub fn others(can: &str, key: bool) -> String {
    if key { format!(" can {can} if it knows the key; there is no encryption, so the key can be read on the way") } else { format!(" can {can}; there is no password (--api-key KEY sets one, and so does the Setup page) and no encryption") }
}
const CAN: &str = "use the model and read its answers";
/// Whether this is the engine behind `serve --ui`. Then that program alone decides who gets in: this one is for this PC, and nobody can open it to the network.
pub fn behind() -> bool { std::env::var_os(BEHIND).is_some() }
pub const BEHIND: &str = "PYROCLAST_BEHIND_UI";

pub struct Server { shared: Arc<Shared>, jobs: Receiver<Job> }

impl Server {
    /// Takes the ports. Requests that come in while the model is loading wait for it.
    pub fn open(ports: &[u16], family: Family, name: String, hosts: Vec<String>, https_host: Option<String>, bind: &str, lan: bool, way: Way, key: Held, drawn: Drawn) -> Result<Server, String> {
        let ip = address(bind, CAN, key.get().is_some())?;
        let mut shared = Shared::new(name, kind(family), hosts, https_host, ports.to_vec(), !ip.is_loopback(), drawn);
        shared.key = key;
        shared.lan = shared.lan.map(|_| Mutex::new(Lan { way, ..Lan::default() }));
        if behind() { shared.lan = None; }
        let shared = Arc::new(shared);
        let (tx, jobs) = channel();
        let mut open = vec![]; // all of them, before the first one answers
        for &p in ports { open.push(TcpListener::bind((ip, p)).map_err(|e| format!("port {p}: {e}"))?); }
        for l in open { listen(l, shared.clone(), tx.clone(), None)?; }
        if lan { if let Err(why) = switch_lan(&shared, &tx, Some(way)) { eprintln!("  no LAN access: {why}"); } } // the model starts all the same
        Ok(Server { shared, jobs })
    }

    /// Answers requests until the program is stopped.
    pub fn run(self, mut e: Box<dyn Engine>, tk: Tokenizer, eyes: Option<std::path::PathBuf>, mut x: Extras) {
        if let Some(s) = x.system_append.take() { let _ = self.shared.system_append.set(s); }
        self.shared.files.store(x.files, SeqCst);
        self.shared.sees.store(eyes.is_some(), SeqCst);
        self.shared.kind.store(kind(tk.family), SeqCst);
        let tk = Arc::new(tk);
        self.shared.vram_experts.store(e.vram_experts(), SeqCst);
        self.shared.all_experts.store(e.all_experts(), SeqCst);
        self.shared.slots.store(e.slots(), SeqCst);
        *self.shared.storage.lock().unwrap() = e.model_storage();
        *self.shared.paths.lock().unwrap() = e.paths();
        { let b = e.stats().bytes; self.shared.work.lock().unwrap().1 = [b[1], b[2]]; } // before the first prompt
        let _ = self.shared.ready.set((tk.clone(), e.max_ctx()));
        if e.slots() > 1 { return self.run_many(e, tk, eyes, x); }
        let mut sources = crate::source::Sources::default();
        while let Some(mut job) = self.wait(&mut *e, &mut x.keeper) {
            if job.cancel.load(SeqCst) { continue; }
            e.set_cancel(job.cancel.clone());
            let t = Instant::now();
            if !job.pictures.is_empty() { if let Err(x) = e.open_eyes(eyes.as_deref(), &job.pictures) { println!("{} {x}", clock()); let _ = job.to.send(Event::Failed(x)); continue; } }
            e.set_pictures(std::mem::take(&mut job.pictures));
            e.split_at(job.base);
            e.passing(job.passing(&tk));
            job.dated(&*e, &x.keeper);
            if let Some(k) = &mut x.keeper { k.before(&mut *e, &job.ids); }
            let swapped = e.switch_to(&job.ids);
            // what the answer may copy is made ready meanwhile, so that it does not hold up the first word
            self.shared.takes(0, job.ids.len());
            e.set_progress(Some(progress_callback(self.shared.clone(), 0, job.return_progress.then(|| job.to.clone()), job.ids.len(), None, 0.0, t)));
            let (prepared, texts) = std::thread::scope(|s| {
                let texts = s.spawn(|| sources.of(&tk, &job.ids));
                let _over = x.progress.map(|every| {         // the thread ends when this is dropped
                    let (over, end) = sync_channel::<()>(0);
                    let (n, pictures) = (job.ids.len(), job.seen);
                    s.spawn(move || while end.recv_timeout(every) == Err(RecvTimeoutError::Timeout) {
                        println!("{}   reading {n} tokens{}: {:.1} s", clock(), if pictures > 0 { format!(", {pictures} picture(s)") } else { String::new() }, t.elapsed().as_secs_f64());
                    });
                    over
                });
                (e.prepare(&job.ids), texts.join().unwrap_or_default())
            });
            e.set_progress(None);
            self.shared.lanes[0].doing.store(IDLE, SeqCst); // with one slot this only says whether a prompt is being read
            let (cached, _) = match prepared { Ok(x) => x, Err(x) => { println!("{} {x}", clock()); let _ = job.to.send(Event::Failed(x)); continue; } };
            e.sources(texts);
            let read_ms = t.elapsed().as_secs_f64() * 1000.0;
            // The engine leaves the last token for generation; close the bar at the full prompt length.
            if job.return_progress { send_progress(&job.to, job.ids.len(), read_ms, cached, job.ids.len()); }
            if job.cancel.load(SeqCst) { println!("{} request cancelled while reading ({} tokens)", clock(), job.ids.len()); continue; }
            self.shared.did_read(job.ids.len().saturating_sub(cached), read_ms);
            let before = e.stats();
            let (first, max, sp) = (*job.ids.last().unwrap(), job.max, job.sp);
            let mut rules = job.rules.take();
            let mut talk = Talk::new(job, &tk, cached, swapped, read_ms, x.progress);
            let writing = Instant::now();
            {
                let _d = Count::new(&self.shared.decoding);
                e.generate(first, max, &sp, rules.as_mut(), &mut |id| talk.token(id, &tk, &self.shared));
            }
            let s = e.stats();
            self.shared.timing(writing.elapsed().as_secs_f64(), before, s, talk.n as u64);
            *self.shared.storage.lock().unwrap() = e.model_storage();
            let told = Told { passes: s.passes - before.passes, guesses: s.guesses.saturating_sub(before.guesses), right: s.right.saturating_sub(before.right), lookups: s.lookups - before.lookups, cold: s.cold - before.cold, fault: e.fault() };
            self.shared.vram_experts.store(e.vram_experts(), SeqCst);
            talk.end(told, rules.as_ref(), &self.shared, e.all_experts() > 0);
        }
    }

    /// The next request. Until it comes, long chats go to the SSD if that is wanted, once the engine has been left alone for a while.
    fn wait(&self, e: &mut dyn Engine, keeper: &mut Option<Keeper>) -> Option<Job> {
        let Some(k) = keeper else { return self.jobs.recv().ok() };
        let (since, mut more) = (Instant::now(), true);
        loop {
            self.files(e, k, &[]);
            match self.jobs.recv_timeout(Duration::from_millis(100)) { Ok(j) => return Some(j), Err(RecvTimeoutError::Timeout) => {} Err(_) => return None }
            if !more || since.elapsed() < k.idle_after() { continue; }
            let mut come = None;
            more = k.idle(e, &mut || { if come.is_none() { come = self.jobs.try_recv().ok(); } come.is_some() || !self.shared.asks.lock().unwrap().is_empty() });
            if come.is_some() { return come; }
        }
    }
    /// Saves and restores what requests have asked for, but not in slots that are at work.
    fn files(&self, e: &mut dyn Engine, k: &Keeper, busy: &[usize]) {
        loop {
            let a = { let mut all = self.shared.asks.lock().unwrap(); let Some(i) = all.iter().position(|a| !busy.contains(&a.slot)) else { return }; all.remove(i) };
            let r = k.answer(e, &a);
            println!("{} {} {}: {}", clock(), if a.save { "save" } else { "restore" }, a.name, match &r { Ok(_) => "done", Err(x) => &x.1 });
            let _ = a.to.send(r);
        }
    }

    /// The same for an engine with several slots. Prompts are read one at a time and in portions, so that the answers that are being
    /// written go on in between; those get their tokens in shared passes. What there is no slot or no room for waits in line.
    fn run_many(self, mut e: Box<dyn Engine>, tk: Arc<Tokenizer>, eyes: Option<std::path::PathBuf>, mut x: Extras) {
        /// A prompt that is being read.
        struct Prompt { job: Job, slot: usize, rules: Option<Rules>, cached: Option<usize>, swapped: bool, serial: u64, read_ms: f64 }
        struct Talking<'a> { talk: Talk, slot: usize, rules: Option<Rules>, serial: u64, _d: Count<'a> }
        let sh = self.shared.clone();
        let (mut waiting, mut reading, mut talks): (VecDeque<Job>, Vec<Prompt>, Vec<Talking>) = Default::default();
        let mut sources = crate::source::Sources::default();
        let pause = Arc::new(AtomicBool::new(false));
        e.set_pause(pause.clone());
        let mut serial = 0;
        loop {
            // new requests
            if waiting.is_empty() && reading.is_empty() && talks.is_empty() {
                match self.wait(&mut *e, &mut x.keeper) { Some(j) => waiting.push_back(j), None => return }
            } else if let Some(k) = &x.keeper {
                self.files(&mut *e, k, &reading.iter().map(|p| p.slot).chain(talks.iter().map(|t| t.slot)).collect::<Vec<_>>());
            }
            pause.store(false, SeqCst);
            while let Ok(j) = self.jobs.try_recv() { waiting.push_back(j); }
            waiting.retain(|w| !w.cancel.load(SeqCst));
            let stopped = |p: &Prompt| p.job.cancel.load(SeqCst);
            for p in reading.iter().filter(|p| stopped(p)) { println!("{} [{}] request cancelled while reading ({} tokens)", clock(), p.slot, p.job.ids.len()); e.finish(p.slot); sh.lanes[p.slot].doing.store(IDLE, SeqCst); }
            reading.retain(|p| !stopped(p));

            // One prompt at a time, so that the next one finds what they have in common; a much shorter one may overtake.
            while let Some(job) = waiting.front_mut() {
                job.dated(&*e, &x.keeper);
                let job = &*job;
                let left = |p: &Prompt, e: &mut Box<dyn Engine>| { e.select(p.slot); p.job.ids.len().saturating_sub(e.tokens().len()) };
                let next = match reading.last() { None => true, Some(p) => reading.len() < 2 && job.ids.len() * 4 < left(p, &mut e) };
                if !next || reading.len() + talks.len() >= e.slots() { break; }
                let mut busy: Vec<(u64, usize)> = reading.iter().map(|p| (p.serial, p.slot)).chain(talks.iter().map(|t| (t.serial, t.slot))).collect();
                busy.sort();
                let busy: Vec<usize> = busy.into_iter().map(|b| b.1).collect();
                if !job.pictures.is_empty() { if let Err(x) = e.open_eyes(eyes.as_deref(), &job.pictures) { println!("{} {x}", clock()); let _ = job.to.send(Event::Failed(x)); waiting.pop_front(); continue; } }
                if let Some(k) = &mut x.keeper { k.before(&mut *e, &job.ids); }
                let Some((slot, swapped)) = e.seat(&job.ids, &job.pictures, &busy) else { break };
                let mut job = waiting.pop_front().unwrap();
                e.set_cancel(job.cancel.clone());
                e.set_pictures(std::mem::take(&mut job.pictures));
                e.split_at(job.base);
                e.passing(job.passing(&tk));
                e.sources(sources.of(&tk, &job.ids));
                serial += 1;
                sh.takes(slot, job.ids.len());
                reading.push(Prompt { rules: job.rules.take(), job, slot, cached: None, swapped, serial, read_ms: 0.0 });
            }
            sh.reading.store(reading.len(), SeqCst);

            // who can go on; the oldest come first
            let mut busy: Vec<(u64, usize)> = reading.iter().map(|p| (p.serial, p.slot)).chain(talks.iter().map(|t| (t.serial, t.slot))).collect();
            busy.sort();
            let go = e.settle(&busy.iter().map(|b| b.1).collect::<Vec<_>>());

            for (_, i) in &busy { if !go.contains(i) { sh.lanes[*i].doing.store(WAITS, SeqCst); } }
            for t in talks.iter().filter(|t| go.contains(&t.slot)) { sh.lanes[t.slot].doing.store(WRITES, SeqCst); }
            for p in reading.iter().filter(|p| go.contains(&p.slot)) { sh.lanes[p.slot].doing.store(READS, SeqCst); }
            // a portion of the newest prompt
            let mut portion = 0.0;
            let mut failure = None;
            if let Some(p) = reading.last_mut().filter(|p| go.contains(&p.slot)) {
                e.select(p.slot);
                let (t, had) = (Instant::now(), e.tokens().len());
                e.set_progress(Some(progress_callback(sh.clone(), p.slot, p.job.return_progress.then(|| p.job.to.clone()), p.job.ids.len(), p.cached, p.read_ms, t)));
                let read = e.read(&p.job.ids, if talks.is_empty() { ALONE } else { PORTION });
                e.set_progress(None);
                match read {
                    Err(x) => failure = Some((x, p.slot)),
                    Ok((cached, _, done)) => {
                        let from = if p.cached.is_none() { cached } else { had };
                        p.cached.get_or_insert(cached);
                        let now = e.tokens().len().min(p.job.ids.len());
                        sh.lanes[p.slot].read.store(now, SeqCst);
                        let read_ms = t.elapsed().as_secs_f64() * 1000.0;
                        p.read_ms += read_ms;
                        portion = read_ms;
                        sh.did_read(if done { p.job.ids.len() } else { now }.saturating_sub(from), read_ms);
                        if done && !p.job.cancel.load(SeqCst) {
                            if p.job.return_progress { send_progress(&p.job.to, p.job.ids.len(), p.read_ms, p.cached.unwrap_or(cached), p.job.ids.len()); }
                            let p = reading.pop().unwrap();
                            e.begin(*p.job.ids.last().unwrap(), p.job.max, &p.job.sp);
                            talks.push(Talking { talk: Talk::new(p.job, &tk, p.cached.unwrap(), p.swapped, p.read_ms, x.progress), slot: p.slot, rules: p.rules, serial: p.serial, _d: Count::new(&sh.decoding) });
                            talks.last_mut().unwrap().talk.slot = Some(p.slot);
                            sh.lanes[p.slot].read.store(sh.lanes[p.slot].prompt.load(SeqCst), SeqCst);
                            sh.lanes[p.slot].doing.store(WRITES, SeqCst);
                            sh.reading.store(reading.len(), SeqCst);
                            // whoever is waiting is read before all others write on: the next prompt may share this one's beginning
                            if !waiting.is_empty() && talks.len() + reading.len() < e.slots() { pause.store(true, SeqCst); }
                        }
                    }
                }
            }
            if let Some((x, slot)) = failure {
                println!("{} {x}", clock());
                let p = reading.pop().unwrap();
                let _ = e.finish(slot);
                sh.lanes[slot].doing.store(IDLE, SeqCst);
                sh.reading.store(reading.len(), SeqCst);
                let _ = p.job.to.send(Event::Failed(x));
            }

            // the answers
            let until = (!reading.is_empty()).then(|| Instant::now() + x.turns.writes(portion));
            let come = std::cell::RefCell::new(vec![]);
            let mut write: Vec<&mut Talking> = talks.iter_mut().filter(|t| go.contains(&t.slot)).collect();
            if !write.is_empty() {
                let (jobs, pause, come, sh, tk) = (&self.jobs, &pause, &come, &sh, &tk);
                let mut takers: Vec<_> = write.iter_mut().map(|t| {
                    let Talking { talk, rules, slot, .. } = &mut **t;
                    let f = move |id: u32| {
                        let go = talk.token(id, tk, sh);
                        if let Ok(j) = jobs.try_recv() { come.borrow_mut().push(j); pause.store(true, SeqCst); }
                        if until.is_some_and(|t| Instant::now() > t) { pause.store(true, SeqCst); }
                        go
                    };
                    (*slot, rules.as_mut(), f)
                }).collect();
                let mut pens: Vec<Pen> = takers.iter_mut().map(|(slot, rules, f)| Pen { slot: *slot, rules: rules.as_deref_mut(), f, over: false }).collect();
                let (before, tokens, started) = (e.stats(), sh.tokens.load(SeqCst), Instant::now());
                e.write(&mut pens);
                sh.timing(started.elapsed().as_secs_f64(), before, e.stats(), sh.tokens.load(SeqCst).saturating_sub(tokens));
                let over: Vec<usize> = pens.iter().filter(|p| p.over).map(|p| p.slot).collect();
                drop(pens);
                drop(takers);
                let mut i = 0;
                while i < talks.len() {
                    // one that waits in RAM can be cancelled as well
                    if !over.contains(&talks[i].slot) && !talks[i].talk.job.cancel.load(SeqCst) { i += 1; continue; }
                    let t = talks.remove(i);
                    let told = e.finish(t.slot);
                    sh.vram_experts.store(e.vram_experts(), SeqCst);
                    *sh.storage.lock().unwrap() = e.model_storage();
                    drop(t._d);
                    sh.lanes[t.slot].doing.store(IDLE, SeqCst);
                    t.talk.end(told, t.rules.as_ref(), sh, e.all_experts() > 0);
                }
            }
            for j in come.into_inner() { waiting.push_back(j); }
        }
    }
}
/// Tokens of a prompt read at once while answers are being written, and while none is.
const PORTION: usize = 2048;
const ALONE: usize = 16384;
/// How long the answers go on between two portions of a prompt, at least (see Turns).
const WRITING: Duration = Duration::from_millis(250);

impl Job {
    /// Before anyone looks for what is known of it: a chat with Muse goes on with the date it began with.
    fn dated(&mut self, e: &dyn Engine, keeper: &Option<Keeper>) {
        if let Some(d) = self.day.take() { d.keep(&mut self.ids, e.known().into_iter().chain(keeper.iter().flat_map(Keeper::saved))); }
    }
    /// NemoChonk without thoughts: the empty thought that starts this answer is not part of the chat afterwards.
    fn passing(&self, tk: &Tokenizer) -> usize { if tk.family == Family::Tekken && self.ids.ends_with(&[tk.c.think, tk.c.think_end]) { 2 } else { 0 } }
}
/// The lines of `--progress` while an answer is written: the speed since the last one, and since the first token.
struct Pace { every: Option<Duration>, first: Instant, last: Instant, had: usize }
impl Pace {
    fn new(every: Option<Duration>, now: Instant) -> Pace { Pace { every, first: now, last: now, had: 1 } }
    /// `n`: tokens so far. The first one starts the clock.
    fn tick(&mut self, now: Instant, n: usize, thinking: bool) -> Option<String> {
        let every = self.every?;
        if n <= 1 { *self = Pace::new(self.every, now); return None; }
        let t = now.saturating_duration_since(self.last);
        if t < every { return None; }
        let all = now.saturating_duration_since(self.first).as_secs_f64();
        let line = format!("wrote {n:>5} tokens | {:5.1} tok/s (avg {:5.1}) | {all:5.1} s{}", (n - self.had) as f64 / t.as_secs_f64(), (n - 1) as f64 / all, if thinking { " (thinking)" } else { "" });
        (self.last, self.had) = (now, n);
        Some(line)
    }
}
/// An answer that is being written, as its reader sees it.
struct Talk { pace: Pace, job: Job, a: Answer, muse: bool, slot: Option<usize>, cached: usize, swapped: bool, pictures: usize, read_ms: f64, n: usize, over: bool, first: Instant, thinking: bool, thought: usize, out: Vec<Piece>, wrote: Vec<u32>, said: (String, String, Vec<(String, String)>) }
impl Talk {
    fn new(mut job: Job, tk: &Tokenizer, cached: usize, swapped: bool, read_ms: f64, progress: Option<Duration>) -> Talk {
        let (stops, tools, schemas) = (std::mem::take(&mut job.stops), std::mem::take(&mut job.tools), std::mem::take(&mut job.schemas));
        let a = match tk.family {
            Family::Qwen => Answer::qwen(&job.start, stops, job.one_call, tools, schemas, job.begun.contains(&tk.c.think) && !job.begun.contains(&tk.c.think_end)),
            Family::Muse => Answer::muse(&job.start, stops, job.one_call, tools, schemas, crate::muse::chat::within(&job.ids)),
            Family::DeepSeek => Answer::deepseek(&job.start, stops, job.one_call, tools, schemas, job.ids.last() == Some(&tk.c.think)),
            Family::Gemma => Answer::gemma(&job.start, stops, job.one_call, tools, schemas, job.begun.contains(&tk.c.think)),
            Family::Hy4 => Answer::hy4(&job.start, stops, job.one_call, tools, schemas, within_thought(&job.ids, &job.begun, tk)),
            Family::Tekken => Answer::new(&job.start, stops, job.one_call, tools),
        };
        Talk { pace: Pace::new(progress, Instant::now()), a, muse: tk.family == Family::Muse, slot: None, cached, swapped, pictures: job.seen, read_ms, n: 0, over: false, first: Instant::now(), thinking: within_thought(&job.ids, &job.begun, tk), thought: 0, out: vec![], wrote: std::mem::take(&mut job.begun), said: Default::default(), job }
    }
    /// Takes the next token. Whether the answer goes on.
    fn token(&mut self, id: u32, tk: &Tokenizer, sh: &Shared) -> bool {
        if self.n == 0 { self.first = Instant::now(); }
        self.n += 1;
        sh.lanes[self.slot.unwrap_or(0)].written.store(self.n, Relaxed);
        if self.muse {} else if id == tk.c.think { self.thinking = true; } else if id == tk.c.think_end { self.thinking = false; } else if self.thinking { self.thought += 1; }
        sh.tokens.fetch_add(1, Relaxed);
        self.over = !self.a.token(id, tk.bytes(id), tk.is_special(id), &mut self.out);
        if id != tk.c.eos { self.wrote.push(id); }
        if self.muse { match self.out.last() { Some(Piece::Think(_)) => self.thinking = true, Some(_) => self.thinking = false, None => {} } if self.thinking { self.thought += 1; } } // it has no marks around its thoughts
        if self.pace.every.is_some() { if let Some(line) = self.pace.tick(Instant::now(), self.n, self.thinking) { println!("{}   {}{line}", clock(), self.slot.map_or(String::new(), |s| format!("[{s}] "))); } }
        for p in &self.out { match p { Piece::Think(t) => self.said.0 += t, Piece::Text(t) => self.said.1 += t, Piece::Call { name, args } => self.said.2.push((name.clone(), args.clone())), Piece::CallDelta { name, args, .. } => match name { Some(n) => self.said.2.push((n.clone(), args.clone())), None => if let Some(last) = self.said.2.last_mut() { last.1 += args; } } } }
        for p in self.out.drain(..) { if self.job.to.send(Event::Piece(p)).is_err() { self.job.cancel.store(true, SeqCst); } }
        !self.over && !self.job.cancel.load(Relaxed)
    }
    /// The last pieces, the numbers, and a line for the window.
    fn end(mut self, told: Told, rules: Option<&Rules>, sh: &Shared, experts: bool) {
        let (n, job) = (self.n, &self.job);
        if !self.over && told.fault.is_none() { self.a.finish(&mut self.out); for p in self.out.drain(..) { let _ = job.to.send(Event::Piece(p)); } }
        if self.a.ended && job.start == prompt::Start::Text { sh.memory.lock().unwrap().add(prompt::meaning(&self.said.0, &self.said.1, self.said.2.iter().map(|c| (c.0.as_str(), c.1.clone()))), self.wrote); }
        let finish = if told.fault.is_some() { "broken off" } else if !self.over { "length" } else if self.a.calls > 0 { "tool_calls" } else { "stop" };
        let r = Report { finish, prompt: job.ids.len(), cached: self.cached, written: n, thought: self.thought, drafted: told.guesses as usize, accepted: told.right as usize, experts: told.lookups, there: told.lookups.saturating_sub(told.cold), read_ms: self.read_ms, write_ms: self.first.elapsed().as_secs_f64() * 1000.0 };
        *sh.last.lock().unwrap() = r.timings();
        sh.read_tokens.fetch_add((r.prompt - r.cached) as u64, Relaxed);
        sh.read_us.fetch_add((r.read_ms * 1000.0) as u64, Relaxed);
        sh.wrote_tokens.fetch_add(r.written as u64, Relaxed); // together with their time, or a rate made of both would jump
        sh.wrote_us.fetch_add((r.write_ms * 1000.0) as u64, Relaxed);
        sh.cached.fetch_add(r.cached as u64, Relaxed);
        sh.just_read.store((r.prompt - r.cached) as u64, Relaxed);
        sh.just_wrote.store(r.written as u64, Relaxed);
        println!("{} {}read {} of {} tokens in {:.2} s{}{} | wrote {n} at {:.1} tok/s, {:.2} per pass{}{}{} | {}", clock(), self.slot.map_or(String::new(), |s| format!("[{s}] ")), r.prompt - r.cached, r.prompt, r.read_ms / 1000.0,
            if self.pace.every.is_some() && r.prompt > r.cached { format!(" ({:.0} tok/s)", (r.prompt - r.cached) as f64 / (r.read_ms / 1000.0).max(1e-9)) } else { String::new() },
            if self.swapped { " (conversation restored)" } else { "" }, n.saturating_sub(1) as f64 / (r.write_ms / 1000.0).max(1e-9), n as f64 / told.passes.max(1) as f64,
            if experts { format!(", {:.0}% of experts in VRAM", 100.0 * (1.0 - told.cold as f64 / told.lookups.max(1) as f64)) } else { String::new() },
            if self.pictures > 0 { format!(" | {} picture(s)", self.pictures) } else { String::new() }, rules.map_or(String::new(), |r| r.told()), if job.cancel.load(SeqCst) { "cancelled" } else { finish });
        let _ = job.to.send(match told.fault { Some(why) => Event::Failed(why.into()), None => Event::Done(r) });
    }
}

/// Whether the prompt ends within a thought. Some models have a line break after the mark, so what the chat code has begun counts as well.
fn within_thought(ids: &[u32], begun: &[u32], tk: &Tokenizer) -> bool {
    tk.family != Family::Muse && (ids.last() == Some(&tk.c.think) || begun.contains(&tk.c.think) && !begun.contains(&tk.c.think_end))
}

fn now() -> f64 { SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64()) }
fn clock() -> String { let s = now() as u64; format!("{:02}:{:02}:{:02}Z", s / 3600 % 24, s / 60 % 60, s % 60) }

// ---------------------------------------------------------------- HTTP
pub struct Request { pub method: String, pub path: String, /// what follows the question mark
    pub query: String, pub origin: Option<String>, pub host: String, /// the key it carries
    pub bearer: Option<String>, pub cookie: String, pub keep: bool, pub body: Vec<u8> }

fn line(r: &mut impl BufRead, left: &mut usize) -> std::io::Result<String> {
    let mut b = vec![];
    r.by_ref().take(*left as u64).read_until(b'\n', &mut b)?;
    *left -= b.len();
    if !b.ends_with(b"\n") { return Err(std::io::ErrorKind::UnexpectedEof.into()); }
    Ok(String::from_utf8_lossy(&b).trim_end().to_string())
}
/// The body of a request, which has not been read yet.
pub struct Body { pub len: usize, go_on: bool }
impl Body {
    /// Without `keep` it is thrown away as it comes: whoever is refused must not fill the RAM. It is read all the same, or closing would cut off the answer.
    pub fn read(self, r: &mut BufReader<TcpStream>, q: &mut Request, keep: bool) -> std::io::Result<()> {
        if self.go_on && self.len > 0 { r.get_mut().write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?; }
        let mut body = r.by_ref().take(self.len as u64);
        let n = if keep { body.read_to_end(&mut q.body)? as u64 } else { std::io::copy(&mut body, &mut std::io::sink())? };
        if n < self.len as u64 { return Err(std::io::ErrorKind::UnexpectedEof.into()); }
        Ok(())
    }
}
/// A request without its body. Ok(Err(..)): one that deserves an error answer.
pub fn read_head(r: &mut BufReader<TcpStream>) -> std::io::Result<Result<(Request, Body), (u16, &'static str)>> {
    let mut left = 64 << 10;
    let first = line(r, &mut left)?;
    let mut w = first.split(' ');
    let (method, at) = (w.next().unwrap_or("").to_string(), w.next().unwrap_or(""));
    let (path, query) = at.split_once('?').map_or((at.to_string(), String::new()), |x| (x.0.into(), x.1.into()));
    let mut q = Request { method, path, query, origin: None, host: String::new(), bearer: None, cookie: String::new(), keep: !first.ends_with("HTTP/1.0"), body: vec![] };
    let (mut len, mut go_on) = (0usize, false);
    loop {
        let l = line(r, &mut left)?;
        if l.is_empty() { break; }
        let Some((k, v)) = l.split_once(':') else { return Ok(Err((400, "bad header"))) };
        let v = v.trim();
        match k.to_ascii_lowercase().as_str() {
            "content-length" => match v.parse() { Ok(n) => len = n, Err(_) => return Ok(Err((400, "bad Content-Length"))) },
            "transfer-encoding" => return Ok(Err((411, "send the body with a Content-Length"))),
            "connection" => if v.eq_ignore_ascii_case("close") { q.keep = false; },
            "expect" => go_on = true,
            "origin" => q.origin = Some(v.into()),
            "host" => q.host = v.into(),
            "authorization" => q.bearer = v.split_once(' ').filter(|x| x.0.eq_ignore_ascii_case("bearer")).map(|x| x.1.trim().into()),
            "cookie" => q.cookie = v.into(),
            _ => {}
        }
    }
    if len > MAX_BODY { return Ok(Err((413, "the request is too large"))); }
    Ok(Ok((q, Body { len, go_on })))
}
#[cfg(test)]
pub fn read_request(r: &mut BufReader<TcpStream>) -> std::io::Result<Result<Request, (u16, &'static str)>> {
    let (mut q, body) = match read_head(r)? { Ok(x) => x, Err(e) => return Ok(Err(e)) };
    body.read(r, &mut q, true)?;
    Ok(Ok(q))
}
/// A host without scheme and port, in small letters.
pub fn bare(s: &str) -> String {
    let h = s.strip_prefix("http://").or(s.strip_prefix("https://")).unwrap_or(s);
    (if h.starts_with('[') { h.split_inclusive(']').next().unwrap_or("") } else { h.split(':').next().unwrap_or("") }).to_ascii_lowercase()
}
/// A web page must not reach the engine through the browser of this PC. Its requests carry its own Origin, except when it reads from
/// a name that is its own and was pointed at 127.0.0.1 afterwards (DNS rebinding): only the Host header gives that away, and every
/// connection comes from this PC. So names have to be known. An address is no such name, so it may stand in Host: a proxy on this PC,
/// such as llama-swap, passes on what its client called. `hosts`: names the user trusts (--hosts), for both headers.
pub fn welcome(host: &str, origin: Option<&str>, hosts: &[String], https_host: Option<&str>) -> Result<(), String> {
    let known = |h: &str| matches!(h, "127.0.0.1" | "localhost" | "[::1]") || hosts.iter().any(|x| x == h);
    let address = |h: &str| h.parse::<std::net::Ipv4Addr>().is_ok() || h.strip_prefix('[').and_then(|h| h.strip_suffix(']')).is_some_and(|h| h.parse::<std::net::Ipv6Addr>().is_ok());
    let h = bare(host);
    // Tailscale Serve forwards the original host. Only add the matching HTTPS
    // origin for requests to that name. Explicit --hosts entries keep their scope.
    let https = https_host.filter(|n| host.eq_ignore_ascii_case(n) || host.eq_ignore_ascii_case(&format!("{n}:443")));
    let who = if !known(&h) && !address(&h) && https.is_none() { h } else {
        match origin {
            Some(o) if !known(&bare(o)) && !https.is_some_and(|n| o.eq_ignore_ascii_case(&format!("https://{n}"))) => bare(o),
            _ => return Ok(()),
        }
    };
    Err(format!("only programs on this PC may use this server; if '{who}' is a proxy of yours, write its name on the Settings page or start Pyroclast with --hosts {who}"))
}
pub fn reason(code: u16) -> &'static str { match code { 200 => "OK", 204 => "No Content", 400 => "Bad Request", 401 => "Unauthorized", 403 => "Forbidden", 404 => "Not Found", 405 => "Method Not Allowed", 411 => "Length Required", 413 => "Content Too Large", 501 => "Not Implemented", 507 => "Insufficient Storage", 503 => "Service Unavailable", _ => "Error" } }
fn cors(q: Option<&Request>) -> String {
    q.and_then(|q| q.origin.as_ref()).map_or(String::new(), |o| format!("Access-Control-Allow-Origin: {o}\r\nVary: Origin\r\nAccess-Control-Allow-Headers: content-type, authorization\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n"))
}
pub fn reply(s: &mut TcpStream, q: Option<&Request>, code: u16, body: &str) -> std::io::Result<()> {
    let keep = q.is_some_and(|q| q.keep);
    s.write_all(format!("HTTP/1.1 {code} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{}Connection: {}\r\n\r\n{body}", reason(code), body.len(), cors(q), if keep { "keep-alive" } else { "close" }).as_bytes())
}
pub fn fail(kind: &str, msg: &str) -> String { format!("{{\"error\":{{\"message\":{},\"type\":{},\"code\":null,\"param\":null}}}}", q(msg), q(kind)) }

/// What nobody needs the key for: the question a browser asks beforehand, which never carries it, and /health, which tells scripts and containers whether
/// Pyroclast runs and with which model.
pub fn free(q: &Request) -> bool { q.method == "OPTIONS" || q.method == "GET" && matches!(q.path.as_str(), "/health" | "/v1/health") }
/// Whether the body of a request for the API is worth keeping: not if `welcome` or `knows` will refuse it, nor if nobody reads it.
pub fn heard(q: &Request, hosts: &[String], https_host: Option<&str>, key: Option<&Key>) -> bool {
    !free(q) && key.is_none_or(|k| k.sent(q)) && welcome(&q.host, q.origin.as_deref(), hosts, https_host).is_ok()
}
/// Whether a request may go on. If not, it has been answered; a wrong key only after a while, so that not many can be tried.
pub fn knows(s: &mut TcpStream, q: &Request, key: Option<&Key>) -> std::io::Result<bool> {
    if free(q) || key.is_none_or(|k| k.sent(q)) { return Ok(true); }
    if q.bearer.is_some() { std::thread::sleep(WRONG); }
    reply(s, Some(q), 401, &fail("authentication_error", if q.bearer.is_some() { "this is not the API key of this Pyroclast" } else { "this Pyroclast has an API key: send it with every request (Authorization: Bearer KEY)" })).map(|_| false)
}
/// How long a wrong key waits for its answer.
pub const WRONG: Duration = Duration::from_secs(1);

/// Has the other side closed the connection?
pub fn gone(s: &TcpStream) -> bool {
    let mut b = [0u8; 1];
    if s.set_nonblocking(true).is_err() { return true; }
    let r = s.peek(&mut b);
    let back = s.set_nonblocking(false);
    back.is_err() || match r { Ok(n) => n == 0, Err(e) => e.kind() != std::io::ErrorKind::WouldBlock }
}

/// A port that is open to the network for as long as the user wants.
pub struct Door { at: std::net::SocketAddr, shut: Arc<AtomicBool>, thread: std::thread::JoinHandle<()> }
/// Hands on whoever comes to this port, until `shut` is set and someone knocks.
pub fn attend(l: TcpListener, shut: Option<Arc<AtomicBool>>, to: impl Fn(TcpStream) + Send + 'static) -> Result<std::thread::JoinHandle<()>, String> {
    std::thread::Builder::new().name("http accept".into()).spawn(move || for s in l.incoming() {
        if shut.as_ref().is_some_and(|x| x.load(SeqCst)) { return; } // closes the port
        let Ok(s) = s else { std::thread::sleep(Duration::from_millis(50)); continue };
        to(s);
    }).map_err(|e| e.to_string())
}
fn listen(l: TcpListener, shared: Arc<Shared>, tx: Sender<Job>, shut: Option<Arc<AtomicBool>>) -> Result<std::thread::JoinHandle<()>, String> { attend(l, shut, move |s| meet(s, &shared, &tx)) }
/// The places for connections, MAX_CONNECTIONS of them.
#[derive(Default)]
pub struct Seats(Mutex<Seated>);
#[derive(Default)]
struct Seated { serial: u64, list: Vec<Sitter> }
/// `waits`: since when it has been waiting for a request to come in, as a serial number. None: it is being answered.
struct Sitter { id: u64, waits: Option<u64>, s: TcpStream }
/// Gives the place back when it is dropped.
pub struct Seat { of: Arc<Seats>, id: u64 }
impl Seats {
    /// If no place is free, the connection that has waited longest for its request is closed: a client may send that as slowly as it likes, but not keep
    /// others out with it. None: all of them are being answered.
    pub fn take(self: &Arc<Seats>, s: &TcpStream) -> Option<Seat> {
        let s = s.try_clone().ok()?;
        let mut t = self.0.lock().unwrap();
        if t.list.len() >= MAX_CONNECTIONS {
            let (_, i) = t.list.iter().enumerate().filter_map(|(i, x)| Some((x.waits?, i))).min()?;
            let _ = t.list.swap_remove(i).s.shutdown(std::net::Shutdown::Both); // ends the read in its thread
        }
        t.serial += 1;
        let id = t.serial;
        t.list.push(Sitter { id, waits: Some(id), s });
        Some(Seat { of: self.clone(), id })
    }
}
impl Seat {
    /// From here on it waits for the next request.
    pub fn waits(&self) {
        let mut t = self.of.0.lock().unwrap();
        t.serial += 1;
        let now = t.serial;
        if let Some(x) = t.list.iter_mut().find(|x| x.id == self.id) { x.waits = Some(now); }
    }
    /// The request is there, and the place is kept until it has been answered. False: the place is gone.
    pub fn served(&self) -> bool { self.of.0.lock().unwrap().list.iter_mut().find(|x| x.id == self.id).map(|x| x.waits = None).is_some() }
}
impl Drop for Seat { fn drop(&mut self) { self.of.0.lock().unwrap().list.retain(|x| x.id != self.id); } }
/// Every connection has its own thread.
fn meet(s: TcpStream, shared: &Arc<Shared>, tx: &Sender<Job>) {
    let (shared, tx) = (shared.clone(), tx.clone());
    let Some(seat) = shared.connections.take(&s) else { return }; // dropping it closes it
    let _ = std::thread::Builder::new().name("http".into()).spawn(move || { let _ = serve(s, &seat, &shared, &tx); });
}
/// Where other devices reach this PC: --lan-bind and --lan-port, or what the page sends.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Way { /// 0.0.0.0: every address that this PC has in a network
    pub ip: std::net::Ipv4Addr, /// None: the server's own ports
    pub port: Option<u16> }
impl Default for Way { fn default() -> Way { Way { ip: std::net::Ipv4Addr::UNSPECIFIED, port: None } } }
impl Way {
    /// `own`: the server's first port. Whoever names that one gets all of its own, as without a choice.
    pub fn new(ip: &str, port: Option<f64>, own: u16) -> Result<Way, String> {
        let ip = ip.parse().map_err(|_| format!("'{ip}' is not an IPv4 address. 0.0.0.0 stands for all addresses of this PC"))?;
        match port {
            Some(p) if p.fract() != 0.0 || !(1.0..=65535.0).contains(&p) => Err("Choose a port from 1 to 65535".into()),
            p => Ok(Way { ip, port: p.map(|p| p as u16).filter(|p| *p != own) }),
        }
    }
    /// {"bind": ..., "port": ...}, both only if they are chosen.
    pub fn asked(b: &J, own: u16) -> Result<Way, String> {
        let port = match b.get("port") { None | Some(J::Null) => None, Some(p) => Some(p.num().unwrap_or(0.0)) };
        Way::new(b.get("bind").and_then(J::str).unwrap_or("0.0.0.0"), port, own)
    }
    /// The addresses it stands for, of those that this PC has.
    pub fn addresses(&self, all: Vec<std::net::Ipv4Addr>) -> Result<Vec<std::net::Ipv4Addr>, String> {
        if all.is_empty() { return Err("this PC has no address in a network".into()); }
        if self.ip.is_unspecified() { return Ok(all); }
        if all.contains(&self.ip) { Ok(vec![self.ip]) } else { Err(format!("{} is not an address of this PC in a network", self.ip)) }
    }
    pub fn json(&self, own: u16) -> String { format!("\"lan_bind\":\"{}\",\"lan_port\":{}", self.ip, self.port.unwrap_or(own)) }
}
/// The doors to the network, and where they are, or will be when they are opened.
#[derive(Default)]
pub struct Lan { doors: Vec<Door>, pub way: Way }

/// Opens the ports on this PC's addresses in its network, or closes them again. While it is off nothing listens there, so there is
/// nothing to reach and no firewall asks.
fn switch_lan(sh: &Arc<Shared>, tx: &Sender<Job>, way: Option<Way>) -> Result<(), String> { switch_doors(sh, tx, way, crate::ui::lan_ips) }
fn switch_doors(sh: &Arc<Shared>, tx: &Sender<Job>, way: Option<Way>, ips: impl Fn() -> Vec<std::net::Ipv4Addr>) -> Result<(), String> {
    let (to, jobs) = (sh.clone(), tx.clone());
    switch_ports(&sh.lan, &sh.open, &sh.ports, way, ips, &others(CAN, sh.key.get().is_some()), move |s| meet(s, &to, &jobs))
}
/// The same for whoever has such doors. `way`: where they are to be, None closes them; `open` says whether they are, `told` what that means,
/// and `to` gets those who come through them.
pub fn switch_ports(lan: &Option<Mutex<Lan>>, open: &AtomicBool, ports: &[u16], way: Option<Way>, ips: impl Fn() -> Vec<std::net::Ipv4Addr>, told: &str, to: impl Fn(TcpStream) + Clone + Send + 'static) -> Result<(), String> {
    let Some(lan) = lan else { return Err("Pyroclast was started with --bind, which decides this".into()) };
    let mut lan = lan.lock().unwrap();
    let Some(way) = way else {
        if lan.doors.is_empty() { return Ok(()); }
        open.store(false, SeqCst); // connections that are still there get no more answers either
        lan.doors.drain(..).for_each(close);
        eprintln!("  LAN access off");
        return Ok(());
    };
    if !lan.doors.is_empty() && lan.way == way { return Ok(()); }
    let ports = way.port.map_or(ports.to_vec(), |p| vec![p]);
    let all: Vec<std::net::SocketAddr> = way.addresses(ips())?.iter().flat_map(|&ip| ports.iter().map(move |&p| (ip, p).into())).collect();
    // the new ones first: if one of them does not open, everything stays as it was
    let new = all.iter().filter(|a| !lan.doors.iter().any(|d| d.at == **a)).map(|&at| TcpListener::bind(at).map(|l| (at, l)).map_err(|e| format!("{at}: {e}"))).collect::<Result<Vec<_>, _>>()?;
    let (stay, gone): (Vec<Door>, Vec<Door>) = lan.doors.drain(..).partition(|d| all.contains(&d.at));
    lan.doors = stay;
    gone.into_iter().for_each(close);
    open.store(true, SeqCst);
    for (at, l) in new { let shut = Arc::new(AtomicBool::new(false)); lan.doors.push(Door { at, thread: attend(l, Some(shut.clone()), to.clone())?, shut }); }
    lan.way = way;
    eprintln!("  LAN access on: every device in this network{told}");
    Ok(())
}
fn close(d: Door) {
    d.shut.store(true, SeqCst);
    // if the address is gone, its port has gone with it, and nobody can knock
    if TcpStream::connect_timeout(&d.at, Duration::from_secs(1)).is_ok() { let _ = d.thread.join(); }
}
/// Whether this connection comes from this very PC: over loopback, or over one of this PC's own addresses.
pub fn local_peer(s: &TcpStream) -> bool {
    let (Ok(peer), Ok(local)) = (s.peer_addr(), s.local_addr()) else { return false };
    peer.ip().is_loopback() || peer.ip() == local.ip()
}
/// Whether somebody at this PC asks. Not a proxy on this PC, which passes on what strangers send: it calls the server by another name.
pub fn at_home(local: bool, q: &Request) -> bool { local && matches!(bare(&q.host).as_str(), "127.0.0.1" | "localhost" | "[::1]") }
pub const CLOSED: &str = "LAN access is off. Turn it on in Pyroclast on this PC.";

fn serve(mut s: TcpStream, seat: &Seat, sh: &Arc<Shared>, jobs: &Sender<Job>) -> std::io::Result<()> {
    s.set_nodelay(true)?;
    s.set_read_timeout(Some(Duration::from_secs(120)))?;
    s.set_write_timeout(Some(Duration::from_secs(60)))?;
    let local = local_peer(&s);
    let mut r = BufReader::new(s.try_clone()?);
    loop {
        seat.waits();
        let (mut rq, body) = match read_head(&mut r)? { Ok(x) => x, Err((code, why)) => return reply(&mut s, None, code, &fail("invalid_request_error", why)) };
        let keep = (local || sh.open.load(SeqCst)) && heard(&rq, &sh.hosts, sh.https_host.as_deref(), sh.key.get().as_deref());
        body.read(&mut r, &mut rq, keep)?;
        if !seat.served() { return Ok(()); }
        if !local && !sh.open.load(SeqCst) { return reply(&mut s, None, 403, &fail("forbidden", CLOSED)); }
        if let Err(why) = welcome(&rq.host, rq.origin.as_deref(), &sh.hosts, sh.https_host.as_deref()) { return reply(&mut s, None, 403, &fail("forbidden", &why)); }
        if !knows(&mut s, &rq, sh.key.get().as_deref())? { if rq.keep { continue; } return Ok(()); }
        let path = rq.path.strip_prefix("/v1").unwrap_or(&rq.path);
        match (rq.method.as_str(), path) {
            ("OPTIONS", _) => reply(&mut s, Some(&rq), 204, "")?,
            ("POST", "/_pyroclast/lan") => {
                let mine = at_home(local, &rq);
                let body = std::str::from_utf8(&rq.body).ok().and_then(|t| J::parse(t).ok()).unwrap_or(J::Null);
                let on = match body.get("on") { Some(J::Bool(x)) => Some(*x), _ => None };
                match (on, Way::asked(&body, sh.ports[0])) {
                    _ if !mine => reply(&mut s, Some(&rq), 403, &fail("forbidden", "only this PC can switch LAN access"))?,
                    (None, _) => reply(&mut s, Some(&rq), 400, &fail("invalid_request_error", "body must be {\"on\": true} or {\"on\": false}"))?,
                    (_, Err(why)) => reply(&mut s, Some(&rq), 400, &fail("invalid_request_error", &why))?,
                    (Some(on), Ok(way)) => match switch_lan(sh, jobs, on.then_some(way)) {
                        Ok(()) => reply(&mut s, Some(&rq), 200, &format!("{{\"lan\":{on}}}"))?,
                        Err(why) => reply(&mut s, Some(&rq), 503, &fail("server_error", &format!("LAN access could not be switched: {why}")))?,
                    },
                }
            }
            // the page has a new key, or none any more; to get here it had to know the one before
            ("POST", "/_pyroclast/key") => {
                let said = std::str::from_utf8(&rq.body).ok().and_then(|t| J::parse(t).ok()).and_then(|b| b.get("key").and_then(J::str).map(String::from));
                match said.ok_or("body must be {\"key\": \"...\"}, empty for none".to_string()).and_then(Key::or_none) {
                    _ if !at_home(local, &rq) || rq.origin.is_some() => reply(&mut s, Some(&rq), 403, &fail("forbidden", "only the page on this PC can change the key"))?,
                    Err(why) => reply(&mut s, Some(&rq), 400, &fail("invalid_request_error", &why))?,
                    Ok(k) => { sh.key.set(k); reply(&mut s, Some(&rq), 200, "{}")? }
                }
            }
            ("GET", "/health") => {
                // llama.cpp contract: 503 with an error body while the model loads, so llama-swap keeps polling instead of
                // calling it ready at once. Progress is not reported: set healthCheckTimeout in llama-swap for slow loads.
                // The rest is the same either way, so that a launcher can tell a loading Pyroclast from another program.
                // `arch` and `shim` are what opencode's engine-switch plugin and engines\nemochonk.ps1 look for
                let (code, status, ctx) = sh.ready.get().map_or((503, "\"loading\",\"message\":\"loading model\",\"error\":{\"message\":\"Loading model\",\"type\":\"server_error\"}", 0), |x| (200, "\"ok\"", x.1));
                let (name, arch) = model(sh);
                let way = sh.lan.as_ref().map_or(Way::default(), |l| l.lock().unwrap().way).json(sh.ports[0]);
                let b = format!("{{\"status\":{status},\"engine\":\"pyroclast\",\"version\":\"{}\",\"model\":\"{name}\",\"arch\":\"{arch}\",\"shim\":\"{arch}-tools\",\"tools\":true,\"vision\":{},\"max_ctx\":{ctx},\"vram_experts\":{},\"total_experts\":{},\"lan\":{},\"lan_control\":{},{way}}}", crate::VERSION, sh.sees.load(SeqCst), sh.vram_experts.load(SeqCst), sh.all_experts.load(SeqCst), sh.open.load(SeqCst), sh.lan.is_some());
                reply(&mut s, Some(&rq), code, &b)?
            }
            ("GET", "/stats") => {
                let r = *sh.read.lock().unwrap();
                let storage = *sh.storage.lock().unwrap();
                let timing = *sh.time_per_token.lock().unwrap();
                let b = format!("{{\"active\":{},\"decoding\":{},\"slots\":{},\"queued\":{},\"agents\":[{}],\"prompt\":{},\"chat\":{},\"tokens_total\":{},\"read\":[{},{:.1}],\"last\":{},\"learnt\":{},\"storage\":[{},{},{}],\"token_time\":{},\"work\":[{}],\"paths\":[{}],\"now\":{:.3}}}", sh.active.load(SeqCst), sh.decoding.load(SeqCst), sh.slots.load(SeqCst), sh.queued(), sh.agents(), sh.prompt(), sh.chat(), sh.tokens.load(SeqCst), r.0, r.1, sh.last.lock().unwrap(), Some(crate::habit::SHOWN.lock().unwrap().as_str()).filter(|x| !x.is_empty()).unwrap_or("null"), storage[0], storage[1], storage[2], timing.map_or("null".into(), |t| format!("[{}]", t.map(|x| format!("{x:.4}")).join(","))), sh.work.lock().unwrap().0.map(|x| format!("{x:.3}")).join(","), sh.paths.lock().unwrap().map(|x| format!("{x:.2}")).join(","), now());
                reply(&mut s, Some(&rq), 200, &b)?
            }
            ("GET", "/status") => reply(&mut s, Some(&rq), 200, &status(sh))?,
            ("GET", "/metrics") => {
                let b = metrics(sh);
                let after = if rq.keep { "keep-alive" } else { "close" };
                write!(s, "HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4\r\nContent-Length: {}\r\nConnection: {after}\r\n\r\n{b}", b.len())?
            }
            ("GET", "/models") => {
                reply(&mut s, Some(&rq), 200, &format!("{{\"object\":\"list\",\"data\":[{}]}}", model_details(sh)))?
            }
            ("GET", p) if p.strip_prefix("/models/").is_some_and(|id| id == model(sh).0) => reply(&mut s, Some(&rq), 200, &model_details(sh))?,
            ("GET", "/context") => {
                let ctx = sh.ready.get().map_or(0, |x| x.1);
                reply(&mut s, Some(&rq), 200, &format!("{{\"model\":{},\"n_ctx\":{ctx},\"context_length\":{ctx}}}", q(model(sh).0)))?
            }
            ("GET", "/props") => {
                let ctx = sh.ready.get().map_or(0, |x| x.1);
                reply(&mut s, Some(&rq), 200, &format!("{{\"model_path\":\"{}\",\"total_slots\":{},\"default_generation_settings\":{{\"n_ctx\":{ctx}}},\"modalities\":{{\"vision\":{},\"audio\":false}}}}", model(sh).0, sh.slots.load(SeqCst), sh.sees.load(SeqCst)))?
            }
            ("POST", "/chat/completions") => match chat(&mut s, &rq, sh, jobs, false)? { true => {} false => return Ok(()) },
            ("POST", "/responses") => match chat(&mut s, &rq, sh, jobs, true)? { true => {} false => return Ok(()) },
            ("POST", p) if p.starts_with("/slots/") => match slot(&rq, &p[7..], sh) { Ok(b) => reply(&mut s, Some(&rq), 200, &b)?, Err((code, why)) => reply(&mut s, Some(&rq), code, &fail("invalid_request_error", &why))? },
            (_, "/health" | "/stats" | "/status" | "/metrics" | "/models" | "/context" | "/props" | "/chat/completions" | "/responses") => reply(&mut s, Some(&rq), 405, &fail("invalid_request_error", "wrong method"))?,
            _ => reply(&mut s, Some(&rq), 404, &fail("not_found", "not found"))?,
        }
        if !rq.keep { return Ok(()); }
    }
}

/// POST /slots/0?action=save or restore, with {"filename":"chat1.bin"}: the engine's thread does it when the slot is free.
fn slot(rq: &Request, id: &str, sh: &Shared) -> crate::keep::Answer {
    let bad = |x: &str| (400, x.to_string());
    if sh.ready.get().is_none() { return Err((503, "the model is still being loaded".into())); }
    if !sh.files.load(SeqCst) { return Err((501, "start Pyroclast with --slot-save-path DIR for this".into())); }
    let slot = id.parse().map_err(|_| bad("the slot is a number, as in /slots/0"))?;
    let save = match rq.query.split('&').find_map(|x| x.strip_prefix("action=")) { Some("save") => true, Some("restore") => false, _ => return Err(bad("action is save or restore")) };
    let b = std::str::from_utf8(&rq.body).ok().and_then(|t| J::parse(t).ok()).ok_or_else(|| bad("the body is no JSON"))?;
    let name = b.get("filename").and_then(|n| n.str()).filter(|n| crate::keep::plain(n)).ok_or_else(|| bad("'filename' must be a plain file name, without a folder"))?.to_string();
    let (to, back) = channel();
    sh.asks.lock().unwrap().push(Ask { slot, save, name, to });
    back.recv_timeout(Duration::from_secs(900)).unwrap_or_else(|_| Err((503, "the slot was at work for too long".into())))
}

fn number(b: &J, key: &str, d: f64, min: f64, max: f64) -> Result<f64, String> {
    let Some(v) = b.get(key) else { return Ok(d) };
    v.num().filter(|x| (min..=max).contains(x)).ok_or_else(|| format!("'{key}' must be a number from {min} to {max}"))
}

/// The JSON the answer has to be: None = free text, Some(None) = any object, Some(schema).
fn form(b: &J) -> Result<Option<Option<J>>, String> {
    if b.get("grammar").is_some() { return Err("'grammar' is not supported: use response_format with a json_schema".into()); }
    let Some(f) = b.get("response_format") else { return Ok(b.get("json_schema").map(|s| Some(s.clone()))) };
    match f.get("type").and_then(|t| t.str()) {
        Some("text") => Ok(None),
        Some("json_object") => Ok(Some(f.get("schema").cloned())),
        Some("json_schema") => f.get("json_schema").and_then(|s| s.get("schema")).or(f.get("schema")).map(|s| Some(Some(s.clone()))).ok_or_else(|| "response_format has no json_schema.schema".into()),
        t => Err(format!("response_format '{}' is unknown: use text, json_object or json_schema", t.unwrap_or(""))),
    }
}

/// For programs that watch the server, in the form that Strata has: whether it works, on what, and how long the last request was.
fn status(sh: &Shared) -> String {
    let (busy, waiting) = (sh.active.load(SeqCst), sh.queued());
    let phase = match (busy, sh.decoding.load(SeqCst)) { (0, 0) => "idle", (_, 0) => "prefill", _ => "decode" };
    format!("{{\"busy\":{},\"queued\":{waiting},\"running\":{},\"slots\":{},\"phase\":\"{phase}\",\"prompt_tokens\":{},\"generated\":{},\"model\":\"{}\"}}",
        busy > 0, busy.saturating_sub(waiting), sh.slots.load(SeqCst), sh.just_read.load(SeqCst), sh.just_wrote.load(SeqCst), model(sh).0)
}
/// The counters for Prometheus, under llama.cpp's names, because dashboards know those.
fn metrics(sh: &Shared) -> String {
    let count = |n: &AtomicU64| n.load(SeqCst).to_string();
    let seconds = |us: &AtomicU64| format!("{:.3}", us.load(SeqCst) as f64 / 1e6);
    let (busy, waiting) = (sh.active.load(SeqCst), sh.queued());
    [("prompt_tokens_total", "counter", "Tokens read from prompts.", count(&sh.read_tokens)),
     ("prompt_seconds_total", "counter", "Time spent reading them.", seconds(&sh.read_us)),
     ("tokens_predicted_total", "counter", "Tokens written.", count(&sh.wrote_tokens)),
     ("tokens_predicted_seconds_total", "counter", "Time spent writing them.", seconds(&sh.wrote_us)),
     ("prompt_tokens_cached_total", "counter", "Tokens of prompts that were still known from before.", count(&sh.cached)),
     ("requests_processing", "gauge", "Requests being worked on.", busy.saturating_sub(waiting).to_string()),
     ("requests_deferred", "gauge", "Requests that wait for their turn.", waiting.to_string())]
        .iter().map(|(name, kind, what, value)| format!("# HELP llamacpp:{name} {what}\n# TYPE llamacpp:{name} {kind}\nllamacpp:{name} {value}\n")).collect()
}
/// How words are drawn: as the client says, and what it leaves out as `drawn` or else `prompt::advised` has it.
fn sampling(b: &J, family: Family, thinks: bool, drawn: Drawn) -> Result<Sampling, String> {
    // `repeat_penalty` is llama.cpp's name and looks back 64 tokens, `repetition_penalty` is vLLM's and looks at everything
    let all = b.get("repeat_penalty").is_none() && b.get("repetition_penalty").is_some();
    let back = number(b, "repeat_last_n", if all { -1.0 } else { 64.0 }, -1.0, 1e9)?;
    let mut bias = Bias::default();
    match b.get("logit_bias") {
        None => {}
        Some(J::Obj(of)) => for (t, by) in of {
            let t = t.parse::<u32>().map_err(|_| format!("'logit_bias': {t} is not the number of a token"))?;
            let by = by.num().filter(|x| (-100.0..=100.0).contains(x)).ok_or("'logit_bias' takes numbers from -100 to 100")? as f32;
            if !bias.set(t, by) { return Err(format!("'logit_bias' takes at most {} tokens", Bias::MOST)); }
        },
        _ => return Err("'logit_bias' must be an object".into()),
    }
    let penalty = Penalty { bias,
        repeat: if back == 0.0 { 1.0 } else { number(b, if all { "repetition_penalty" } else { "repeat_penalty" }, 1.0, 0.1, 10.0)? as f32 },
        window: if back < 1.0 { 1 << 16 } else { (back as usize).min(1 << 16) },
        frequency: number(b, "frequency_penalty", 0.0, -2.0, 2.0)? as f32, presence: number(b, "presence_penalty", 0.0, -2.0, 2.0)? as f32,
    };
    let fresh = now().to_bits() ^ 0x5DEE_CE66_D1CE_4E5B;
    let (temp, top_p, min_p, top_k) = prompt::advised(family, thinks);
    let (temp, top_p) = (drawn.temp.unwrap_or(temp), drawn.top_p.unwrap_or(top_p));
    Ok(Sampling {
        temp: number(b, "temperature", temp, 0.0, 10.0)? as f32, top_p: number(b, "top_p", top_p, 0.0, 1.0)?.max(1e-6) as f32,
        min_p: number(b, "min_p", min_p, 0.0, 1.0)? as f32, top_k: number(b, "top_k", top_k, -1.0, 1e9)?.max(0.0) as i32,
        seed: b.get("seed").and_then(|s| s.num()).map_or(fresh, |s| s as i64 as u64), penalty,
    })
}

/// Appends `extra` to the leading system/developer message, or prepends a system message when none exists.
/// Mutates the request body in place. Uses last-key-wins lookup matching `J::get`.
/// Returns Err for content types that cannot be appended to.
fn append_system(b: &mut J, extra: &str) -> Result<(), String> {
    let J::Obj(fields) = b else { return Ok(()); };
    // Last-key-wins: match J::get which uses .rev().find()
    let Some((_, J::Arr(msgs))) = fields.iter_mut().rev().find(|(k, _)| k == "messages") else { return Ok(()); };
    if msgs.is_empty() {
        // Leave the body unchanged; prompt::build() rejects empty messages with the standard 400.
        return Ok(());
    }
    let leading_sys = msgs.first().is_some_and(|m| matches!(crate::prompt::role(m), "system"));
    if !leading_sys {
        msgs.insert(0, J::Obj(vec![("role".into(), J::Str("system".into())), ("content".into(), J::Str(extra.into()))]));
        return Ok(());
    }
    let Some(J::Obj(m)) = msgs.first_mut() else { return Ok(()); };
    // Last-key-wins for content too, matching J::get
    let content = m.iter_mut().rev().find(|(k, _)| k == "content");
    match content {
        Some((_, J::Str(s))) => {
            if !s.is_empty() { s.push_str("\n\n"); }
            s.push_str(extra);
        }
        Some((_, v @ J::Null)) => {
            // Explicit null: replace with the text (J::get filters null, so this matches "missing")
            *v = J::Str(extra.into());
        }
        Some((_, J::Arr(parts))) => {
            // Ensure a whitespace boundary: some families concatenate adjacent parts directly.
            // Scan backward for the last part that renders non-empty text, matching how
            // qwen4::chat::part() renders: bare strings as-is, text parts as their text,
            // thinking/reasoning as empty (skipped), images as a placeholder.
            let needs_sep = parts.iter().rev().find_map(|p| {
                let rendered: Option<&str> = match p {
                    J::Str(s) => Some(s.as_str()),
                    J::Obj(_) => {
                        let kind = p.get("type").and_then(|t| t.str()).unwrap_or("text");
                        match kind {
                            "text" | "input_text" | "output_text" => Some(p.get("text").and_then(|t| t.str()).unwrap_or("")), // missing/null text renders as "", keep scanning
                            "thinking" | "reasoning" => Some(""), // renders empty, keep scanning
                            "image" | "image_url" | "input_image" => Some("\u{1}"), // placeholder: non-empty
                            _ => None, // unknown type: stop scanning
                        }
                    }
                    // Non-object, non-string (Null, Num, Bool, Arr): qwen4::chat::part()
                    // renders all of these as "" (get("type") → None → "text" → get("text") → None → "").
                    _ => Some(""),
                };
                match rendered {
                    Some(r) if r.is_empty() => None,        // empty: keep scanning backward
                    Some(r) => Some(!r.ends_with('\n')),    // non-empty: stop, check newline
                    None => Some(false),                     // unknown type: stop, no separator
                }
            }).unwrap_or(false);
            let text = if needs_sep { format!("\n\n{extra}") } else { extra.to_string() };
            parts.push(J::Obj(vec![("type".into(), J::Str("text".into())), ("text".into(), J::Str(text))]));
        }
        None => m.push(("content".into(), J::Str(extra.into()))),
        Some((_, other)) => {
            return Err(format!("cannot append system prompt to content of type {}", match other {
                J::Bool(_) => "boolean", J::Num(_) => "number", J::Obj(_) => "object", _ => "unknown",
            }));
        }
    }
    Ok(())
}

type Plan = (prompt::Prompt, Sampling, Vec<String>, usize, Option<Rules>);
fn plan(b: &J, tk: &Arc<Tokenizer>, ctx: usize, sh: &Shared) -> Result<Plan, (&'static str, String)> {
    let bad = |e: String| ("invalid_request_error", e);
    if b.get("n").and_then(|n| n.num()).is_some_and(|n| n != 1.0) { return Err(bad("only n = 1 is supported".into())); }
    let form = form(b).map_err(bad)?;
    let sp = sampling(b, tk.family, prompt::thinks(b, tk), sh.drawn).map_err(bad)?;
    let stops: Vec<String> = match b.get("stop") { Some(J::Str(s)) => vec![s.clone()], Some(J::Arr(a)) => a.iter().filter_map(|s| s.str()).map(|s| s.to_string()).collect(), _ => vec![] };
    let look = |url: &str| sh.album.get(Kind::for_model(tk.family), url);
    let p = prompt::build(b, tk, &sh.memory.lock().unwrap(), if sh.sees.load(SeqCst) { Some(&look) } else { None }).map_err(bad)?;
    let rules = match form {
        form if tk.family == Family::Muse && (form.is_some() && p.start == prompt::Start::Text || p.start == prompt::Start::ToolName) => {
            let within = crate::muse::chat::within(&p.ids);
            if within && b.get("messages").and_then(|m| m.arr().last()).is_some_and(|m| m.get("role").and_then(|r| r.str()) == Some("assistant")) { return Err(bad("response_format cannot be combined with an answer that is already begun".into())); }
            let words = sh.words.get_or_init(|| Arc::new(Words::new(tk.clone()))).clone();
            let form = form.filter(|_| p.start == prompt::Start::Text);
            Some(Rules::muse(form.as_ref().map(|s| s.as_ref()), words, &p.tools, within).map_err(|e| bad(format!("response_format: {e}")))?)
        }
        // an answer that has to be a tool call is no JSON answer
        Some(schema) if p.start == prompt::Start::Text => {
            if b.get("messages").and_then(|m| m.arr().last()).is_some_and(|m| m.get("role").and_then(|r| r.str()) == Some("assistant")) { return Err(bad("response_format cannot be combined with an answer that is already begun".into())); }
            let words = sh.words.get_or_init(|| Arc::new(Words::new(tk.clone()))).clone();
            // some models have line breaks after these marks, so what the chat code has begun counts as well
            let (thought, over) = (p.begun.contains(&tk.c.think), p.begun.contains(&tk.c.think_end));
            let r = Rules::new(schema.as_ref(), words, !over && !p.ids.ends_with(&[tk.c.think, tk.c.think_end]) && (tk.family != Family::Gemma || p.ids.last() != Some(&tk.c.think_end)), !p.tools.is_empty()).map_err(|e| bad(format!("response_format: {e}")))?;
            Some(if thought && !over || p.ids.last() == Some(&tk.c.think) { r.thinking() } else { r })
        }
        _ => None,
    };
    // llama.cpp's names and meaning: 0 = no thoughts, -1 = no limit
    let budget = match b.get("reasoning_budget_tokens").or(b.get("thinking_budget_tokens")) {
        None => None,
        Some(v) => match v.num().filter(|n| n.fract() == 0.0 && *n >= -1.0) { Some(n) => (n >= 0.0).then_some(n as usize), None => return Err(bad("'reasoning_budget_tokens' must be a whole number, or -1 for no limit".into())) },
    };
    let rules = match (rules, budget) {
        (r, Some(_)) if tk.family == Family::Muse => r, // it has chosen the model's reasoning strength (muse/chat.rs)
        (Some(r), Some(n)) => Some(r.budget(n)),
        (None, Some(n)) => {
            let words = sh.words.get_or_init(|| Arc::new(Words::new(tk.clone()))).clone();
            let r = Rules::text(words).map_err(bad)?.budget(n);
            Some(if within_thought(&p.ids, &p.begun, tk) { r.thinking() } else { r })
        }
        (r, None) => r,
    };
    let max = match b.get("max_completion_tokens").or(b.get("max_tokens")) { None => usize::MAX, Some(v) => v.num().filter(|&n| n >= 1.0).ok_or_else(|| bad("'max_tokens' must be at least 1".into()))? as usize };
    // nobody has said how long the model may think: its thoughts must not take all of `max_tokens`, or there is no answer (#141)
    let begun = tk.family == Family::Muse && crate::muse::chat::within(&p.ids); // Muse's answer has begun already
    let rules = if max == usize::MAX || !prompt::thoughts_open(b) || rules.is_none() && (begun || p.start != prompt::Start::Text) { rules } else {
        let r = match rules { Some(r) => r, None => Rules::open(tk.clone(), &p.tools, within_thought(&p.ids, &p.begun, tk)).map_err(bad)? };
        Some(r.answer_by(prompt::thoughts_until(max)))
    };
    // NemoChonk at `max` may begin to think in the middle of a call that it has to make, and the call would be lost
    let rules = if tk.family == Family::Tekken && p.start != prompt::Start::Text { Some(match rules { Some(r) => r, None => Rules::open(tk.clone(), &p.tools, false).map_err(bad)? }.no_thoughts()) } else { rules };
    // room for at least a short answer; the wording is the one clients know from llama.cpp
    if p.ids.len() + 64 > ctx { return Err(("exceed_context_size_error", format!("request ({} tokens) exceeds the available context size ({ctx} tokens), try increasing it", p.ids.len()))); }
    Ok((p, sp, stops.into_iter().filter(|s| !s.is_empty()).collect(), max, rules))
}

/// Returns whether the connection can be used again.
fn chat(s: &mut TcpStream, rq: &Request, sh: &Shared, jobs: &Sender<Job>, responses: bool) -> std::io::Result<bool> {
    let _active = Count::new(&sh.active);
    let b = match std::str::from_utf8(&rq.body).map_err(|e| e.to_string()).and_then(J::parse) { Ok(b) => b, Err(e) => { reply(s, Some(rq), 400, &fail("invalid_request_error", &format!("bad JSON: {e}")))?; return Ok(rq.keep); } };
    let b = if !responses { b } else { match crate::responses::to_chat(&b) { Ok(b) => b, Err(e) => { reply(s, Some(rq), 400, &fail("invalid_request_error", &e))?; return Ok(rq.keep); } } };
    let (tk, ctx) = loop {
        if let Some(x) = sh.ready.get() { break x; }
        if gone(s) { return Ok(false); }
        std::thread::sleep(Duration::from_millis(100));
    };
    let mut b = b;
    if let Some(extra) = sh.system_append.get() {
        if let Err(e) = append_system(&mut b, extra) {
            reply(s, Some(rq), 400, &fail("invalid_request_error", &e))?;
            return Ok(rq.keep);
        }
    }
    let (p, sp, stops, max, rules) = match plan(&b, tk, *ctx, sh) { Ok(x) => x, Err((kind, e)) => { reply(s, Some(rq), 400, &fail(kind, &e))?; return Ok(rq.keep); } };
    let id = format!("chatcmpl-pyro{:x}-{}", now() as u64, sh.serial.fetch_add(1, SeqCst));
    let made = now() as u64;
    let model = b.get("model").and_then(|m| m.str()).unwrap_or(model(sh).0).to_string();
    let one_call = b.get("parallel_tool_calls") == Some(&J::Bool(false));
    let cancel = Arc::new(AtomicBool::new(false));
    let (to, events) = channel();
    let stream = b.get("stream").is_some_and(|x| x.is_true());
    let return_progress = !responses && stream && b.get("return_progress").is_some_and(|x| x.is_true());
    let day = if tk.family == Family::Muse { crate::muse::chat::Day::of(&p.ids, p.base, &b, tk) } else { None };
    if jobs.send(Job { day, seen: p.pictures.len(), begun: p.begun, schemas: p.schemas, ids: p.ids, base: p.base, start: p.start, stops, one_call, tools: p.tools, max, sp, rules, pictures: p.pictures, to, cancel: cancel.clone(), return_progress }).is_err() { reply(s, Some(rq), 500, &fail("engine_error", "the engine has stopped"))?; return Ok(false); }
    let r = if responses { answer(s, rq, &events, &mut crate::responses::Writer::new(stream, id.rsplit("pyro").next().unwrap_or(&id), made, &model)) }
        else if stream { streamed(s, rq, &b, &events, &id, made, &model) } else { whole(s, rq, &events, &id, made, &model) };
    if !matches!(r, Ok(Some(_))) { cancel.store(true, SeqCst); } // the client left or cannot be written to
    r.map(|k| k.unwrap_or(false))
}

// Queues, long prompts and buffered tool calls can leave an event stream silent.
// An SSE comment keeps the connection alive without sending an event to the client.
const KEEPALIVE: Duration = Duration::from_secs(15);
fn write_sse(s: &mut impl Write, sent: &mut Option<Instant>, bytes: &[u8], now: Instant) -> std::io::Result<()> {
    let Some(last) = sent else { return Ok(()) }; // a single JSON reply
    if !bytes.is_empty() {
        s.write_all(bytes)?;
    } else if now.duration_since(*last) >= KEEPALIVE {
        s.write_all(b": keepalive\n\n")?;
    } else { return Ok(()); }
    *last = now;
    Ok(())
}

/// The next event, or None if the client went away or the engine died.
fn next(s: &mut TcpStream, ev: &Receiver<Event>, seen: &mut Instant, sent: &mut Option<Instant>) -> std::io::Result<Option<Event>> {
    let poll = Duration::from_millis(250);
    loop {
        if seen.elapsed() >= poll { *seen = Instant::now(); if gone(s) { return Ok(None); } }
        match ev.recv_timeout(poll) {
            Ok(e) => return Ok(Some(e)),
            Err(RecvTimeoutError::Timeout) => write_sse(s, sent, b"", Instant::now())?,
            Err(RecvTimeoutError::Disconnected) => return Ok(None),
        }
    }
}
fn call_json(index: Option<usize>, id: &str, n: usize, name: &str, args: &str) -> String {
    let tail = id.rsplit("pyro").next().unwrap_or(id);
    format!("{{{}\"id\":\"call_{tail}-{n}\",\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}", index.map_or(String::new(), |i| format!("\"index\":{i},")), q(name), q(args))
}

/// Mark whether a streamed tool-call fragment completes its call. Older
/// engines omit this field and remain whole-call compatible.
fn with_end(mut json: String, end: bool) -> String {
    json.pop();
    json.push_str(if end { ",\"end\":true}" } else { ",\"end\":false}" });
    json
}

fn progress_chunk(head: &str, p: &Progress) -> String {
    let body = format!("{{\"total\":{},\"cache\":{},\"processed\":{},\"time_ms\":{:.1}}}", p.total, p.cache, p.processed, p.time_ms);
    format!("data: {head},\"choices\":[],\"prompt_progress\":{body}}}\n\n")
}

fn progress_advances(last: Option<usize>, processed: usize) -> bool {
    last.is_none_or(|last| processed > last)
}

fn streamed(s: &mut TcpStream, rq: &Request, b: &J, ev: &Receiver<Event>, id: &str, made: u64, model: &str) -> std::io::Result<Option<bool>> {
    s.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n{}Connection: close\r\n\r\n", cors(Some(rq))).as_bytes())?;
    let head = format!("{{\"id\":\"{id}\",\"object\":\"chat.completion.chunk\",\"created\":{made},\"model\":{}", q(model));
    let chunk = |delta: &str, finish: &str, more: &str| format!("data: {head},\"choices\":[{{\"index\":0,\"delta\":{delta},\"finish_reason\":{finish}}}]{more}}}\n\n");
    s.write_all(chunk("{\"role\":\"assistant\",\"content\":\"\"}", "null", "").as_bytes())?;
    let mut sent = Some(Instant::now());
    let (mut seen, mut n) = (Instant::now(), 0);
    let mut open: Option<usize> = None; // the tool call being written, if any
    let mut last_processed = None;
    loop {
        let Some(mut e) = next(s, ev, &mut seen, &mut sent)? else { return Ok(None) };
        // everything that is already there goes out in one write
        let mut o = String::new();
        loop {
            match e {
                Event::Piece(Piece::Think(t)) => o += &chunk(&format!("{{\"reasoning_content\":{}}}", q(&t)), "null", ""),
                Event::Piece(Piece::Text(t)) => o += &chunk(&format!("{{\"content\":{}}}", q(&t)), "null", ""),
                Event::Piece(Piece::Call { name, args }) => {
                    if let Some(open) = open.take() { n = open + 1; }
                    let json = with_end(call_json(Some(n), id, n, &name, &args), true);
                    o += &chunk(&format!("{{\"tool_calls\":[{}]}}", json), "null", "");
                    n += 1;
                }
                Event::Piece(Piece::CallDelta { name, args, end }) => match name {
                    Some(name) => {
                        let i = n;
                        open = Some(i);
                        let json = with_end(call_json(Some(i), id, i, &name, &args), end);
                        o += &chunk(&format!("{{\"tool_calls\":[{}]}}", json), "null", "");
                        if end { n = i + 1; open = None; }
                    }
                    None => {
                        let i = open.unwrap_or(n);
                        let json = format!("{{\"index\":{},\"function\":{{\"arguments\":{}}}}}", i, q(&args));
                        o += &chunk(&format!("{{\"tool_calls\":[{}]}}", with_end(json, end)), "null", "");
                        if end { n = i + 1; open = None; }
                    }
                }
                Event::Progress(p) => {
                    // A new portion can repeat the last position; keep the stream monotonic.
                    if progress_advances(last_processed, p.processed) {
                        o += &progress_chunk(&head, &p);
                        last_processed = Some(p.processed);
                    }
                }
                Event::Failed(x) => { s.write_all(format!("{o}data: {}\n\n", fail("engine_error", &x)).as_bytes())?; return Ok(Some(false)); }
                Event::Done(r) => {
                    o += &chunk("{}", &q(r.finish), &format!(",\"timings\":{}", r.timings()));
                    if b.get("stream_options").and_then(|x| x.get("include_usage")).is_some_and(|x| x.is_true()) { o += &format!("data: {head},\"choices\":[],\"usage\":{}}}\n\n", r.usage()); }
                    o += "data: [DONE]\n\n";
                    s.write_all(o.as_bytes())?;
                    return Ok(Some(false));
                }
            }
            match ev.try_recv() { Ok(x) => e = x, Err(_) => break }
        }
        write_sse(s, &mut sent, o.as_bytes(), Instant::now())?;
    }
}

/// The answer to a Responses API request, streamed or whole.
fn answer(s: &mut TcpStream, rq: &Request, ev: &Receiver<Event>, w: &mut crate::responses::Writer) -> std::io::Result<Option<bool>> {
    if w.stream { s.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n{}Connection: close\r\n\r\n{}", cors(Some(rq)), w.start()).as_bytes())?; }
    let mut sent = w.stream.then(Instant::now);
    let mut seen = Instant::now();
    loop {
        let Some(mut e) = next(s, ev, &mut seen, &mut sent)? else { return Ok(None) };
        let mut o = String::new();
        loop {
            match e {
                Event::Piece(p) => o += &w.piece(p),
                Event::Progress(_) => {},
                Event::Failed(x) if w.stream => { s.write_all((o + &w.failed(&x)).as_bytes())?; return Ok(Some(false)); }
                Event::Failed(x) => { reply(s, Some(rq), 500, &fail("engine_error", &x))?; return Ok(Some(rq.keep)); }
                Event::Done(r) => {
                    let end = w.finish(r.finish, r.prompt, r.cached, r.written, r.thought);
                    if w.stream { s.write_all((o + &end).as_bytes())?; return Ok(Some(false)); }
                    reply(s, Some(rq), 200, &end)?;
                    return Ok(Some(rq.keep));
                }
            }
            match ev.try_recv() { Ok(x) => e = x, Err(_) => break }
        }
        write_sse(s, &mut sent, o.as_bytes(), Instant::now())?;
    }
}

fn whole(s: &mut TcpStream, rq: &Request, ev: &Receiver<Event>, id: &str, made: u64, model: &str) -> std::io::Result<Option<bool>> {
    let (mut think, mut text, mut calls) = (String::new(), String::new(), vec![]);
    let mut pending: Option<(String, String)> = None; // a call being written, as fragments
    let mut seen = Instant::now();
    loop {
        match next(s, ev, &mut seen, &mut None)? {
            None => return Ok(None),
            Some(Event::Piece(Piece::Think(t))) => think += &t,
            Some(Event::Piece(Piece::Text(t))) => text += &t,
            Some(Event::Piece(Piece::Call { name, args })) => { if let Some((n, a)) = pending.take() { calls.push(call_json(None, id, calls.len(), &n, &a)); } calls.push(call_json(None, id, calls.len(), &name, &args)); }
            Some(Event::Piece(Piece::CallDelta { name, args, end })) => match name {
                Some(name) => {
                    if let Some((n, a)) = pending.take() { calls.push(call_json(None, id, calls.len(), &n, &a)); }
                    if end { calls.push(call_json(None, id, calls.len(), &name, &args)); }
                    else { pending = Some((name, args)); }
                }
                None => if let Some((_, a)) = &mut pending { *a += &args; if end { let (n, a) = pending.take().unwrap(); calls.push(call_json(None, id, calls.len(), &n, &a)); } }
            },
            Some(Event::Progress(_)) => {},
            Some(Event::Failed(x)) => { reply(s, Some(rq), 500, &fail("engine_error", &x))?; return Ok(Some(rq.keep)); }
            Some(Event::Done(r)) => { if r.finish != "length" { if let Some((n, a)) = pending.take() { calls.push(call_json(None, id, calls.len(), &n, &a)); } }
                let mut m = format!("{{\"role\":\"assistant\",\"content\":{}", if text.is_empty() && !calls.is_empty() { "null".into() } else { q(&text) });
                if !think.is_empty() { m += &format!(",\"reasoning_content\":{}", q(&think)); }
                if !calls.is_empty() { m += &format!(",\"tool_calls\":[{}]", calls.join(",")); }
                reply(s, Some(rq), 200, &format!("{{\"id\":\"{id}\",\"object\":\"chat.completion\",\"created\":{made},\"model\":{},\"choices\":[{{\"index\":0,\"message\":{m}}},\"finish_reason\":\"{}\"}}],\"usage\":{},\"timings\":{}}}", q(model), r.finish, r.usage(), r.timings()))?;
                return Ok(Some(rq.keep));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Way, J};
    use super::{progress_advances, progress_callback, progress_chunk, welcome, Event, Pace, Progress, Report, Shared};
    use std::sync::{mpsc::channel, Arc};
    use std::time::{Duration, Instant};

    #[test]
    fn progress_tells_the_last_and_the_average_speed() {
        let t0 = Instant::now();
        let at = |s: u64| t0 + Duration::from_secs(s);
        let mut p = Pace::new(Some(Duration::from_secs(2)), t0);
        assert!(p.tick(at(10), 1, true).is_none()); // reading took 10 s, which are not counted
        assert!(p.tick(at(11), 100, true).is_none());
        let line = p.tick(at(12), 301, true).unwrap();
        assert!(line.contains("301 tokens") && line.contains("150.0 tok/s (avg 150.0)") && line.contains("(thinking)"), "{line}");
        assert!(p.tick(at(13), 380, false).is_none());
        let line = p.tick(at(14), 461, false).unwrap();
        assert!(line.contains("461 tokens") && line.contains(" 80.0 tok/s (avg 115.0)") && !line.contains("(thinking)"), "{line}");
        assert!(Pace::new(None, t0).tick(at(9), 500, false).is_none());
    }

    #[test]
    fn turns_share_the_time() {
        use super::{Turns, WRITING};
        assert_eq!(Turns::Reading.writes(600.0), WRITING);
        assert_eq!((Turns::Even.writes(600.0), Turns::Writing.writes(600.0)), (Duration::from_millis(600), Duration::from_millis(1200)));
        assert_eq!(Turns::Writing.writes(0.0), WRITING);
        assert!(Turns::parse("even") == Ok(Turns::Even) && Turns::parse("both").is_err());
    }

    /// The makers' values only fill in what the client leaves out.
    #[test]
    fn logit_bias_is_read_or_refused() {
        use super::{sampling, Family, J};
        let ask = |b: &str| sampling(&J::parse(b).unwrap(), Family::Qwen, true, Default::default()).map(|s| s.penalty.bias.all().to_vec());
        for b in ["{}", r#"{"logit_bias": null}"#, r#"{"logit_bias": {}}"#] { assert_eq!(ask(b), Ok(vec![])); }
        assert_eq!(ask(r#"{"logit_bias": {"14190": -4, "13824": 0.5}}"#), Ok(vec![(14190, -4.0), (13824, 0.5)]));
        for b in ["[]", "3", r#"{"wait": -4}"#, r#"{"-1": -4}"#, r#"{"5000": 101}"#, r#"{"5000": "-4"}"#] { assert!(ask(&format!("{{\"logit_bias\": {b}}}")).is_err(), "{b}"); }
        let many = |n: u32| format!("{{\"logit_bias\": {{{}}}}}", (0..n).map(|t| format!("\"{t}\": 1")).collect::<Vec<_>>().join(", "));
        assert!(ask(&many(64)).is_ok() && ask(&many(65)).is_err());
    }
    #[test]
    fn words_are_drawn_as_recommended() {
        use super::{sampling, Family, J};
        let with = |b: &str, f, thinks, drawn| { let s = sampling(&J::parse(b).unwrap(), f, thinks, drawn).unwrap(); (s.temp, s.top_p, s.min_p, s.top_k) };
        let ask = |b: &str, f, thinks| with(b, f, thinks, Default::default());
        // --temp and --top-p take the place of a model's own values, not of what a request says
        let mine = super::Drawn { temp: Some(1.0), top_p: Some(1.0) };
        let (own, given) = (with("{}", Family::Tekken, true, mine), with(r#"{"temperature":0.25,"top_p":0.5}"#, Family::Tekken, true, mine));
        assert_eq!((own.0, own.1, given.0, given.1), (1.0, 1.0, 0.25, 0.5));
        assert_eq!((own.2, own.3), { let a = ask("{}", Family::Tekken, true); (a.2, a.3) });
        for (f, thinks, want) in [(Family::Tekken, true, (0.7, 0.95, 0.005, 0)), (Family::Qwen, true, (1.0, 0.95, 0.0, 20)), (Family::Qwen, false, (0.7, 0.8, 0.0, 20)), (Family::Muse, true, (1.0, 0.95, 0.0, 64)), (Family::DeepSeek, true, (1.0, 1.0, 0.0, 0)), (Family::Gemma, true, (1.0, 0.95, 0.0, 64))] {
            assert_eq!(ask("{}", f, thinks), want);
            assert_eq!(ask(r#"{"temperature": null, "top_p": null}"#, f, thinks), want);
            assert_eq!(ask(r#"{"temperature": 0.25, "top_p": 0.5, "min_p": 0.125, "top_k": 7}"#, f, thinks), (0.25, 0.5, 0.125, 7));
            assert_eq!(ask(r#"{"temperature": 0}"#, f, thinks), (0.0, want.1, want.2, want.3));
        }
    }
    #[test]
    fn whether_the_model_thinks() {
        use super::{prompt::thinks, Family, J};
        let tk = crate::tok::Tokenizer::toy(Family::Qwen, &[]);
        for (b, want) in [("{}", true), (r#"{"reasoning_effort": "low"}"#, true), (r#"{"reasoning_effort": "none"}"#, false), (r#"{"chat_template_kwargs": {"enable_thinking": false}}"#, false), (r#"{"reasoning_budget_tokens": 0}"#, false), (r#"{"reasoning_budget_tokens": 50}"#, true)] {
            assert_eq!(thinks(&J::parse(b).unwrap(), &tk), want, "{b}");
        }
    }

    #[test]
    fn idle_stream_comments_restart_after_each_write() {
        use super::{write_sse, KEEPALIVE};
        let start = Instant::now();
        let mut sent = Some(start);
        let mut out = vec![];
        let mut write = |bytes: &[u8], at| write_sse(&mut out, &mut sent, bytes, start + at).unwrap();
        write(b"", KEEPALIVE / 2);
        write(b"", KEEPALIVE);
        write(b"", KEEPALIVE * 2);
        write(b"data: {}\n\n", KEEPALIVE * 2 + KEEPALIVE / 2);
        write(b"", KEEPALIVE * 3);
        assert_eq!(out, b": keepalive\n\n: keepalive\n\ndata: {}\n\n");
    }

    #[test]
    fn no_comments_for_json_and_failed_writes_do_not_reset_the_timer() {
        use super::{write_sse, KEEPALIVE};
        let start = Instant::now();
        let mut full: &mut [u8] = &mut [];
        write_sse(&mut full, &mut None, b"", start + KEEPALIVE).unwrap();
        let mut sent = Some(start);
        assert!(write_sse(&mut full, &mut sent, b"", start + KEEPALIVE).is_err());
        assert_eq!(sent, Some(start));
    }

    #[test]
    fn timings_carries_draft_tokens() {
        let r = Report { finish: "stop", prompt: 100, cached: 40, written: 30, thought: 0, drafted: 12, accepted: 7, experts: 400, there: 390, read_ms: 50.0, write_ms: 200.0 };
        let t = r.timings();
        assert!(t.contains("\"draft_n\":12"), "{t}");
        assert!(t.contains("\"draft_n_accepted\":7"), "{t}");
        assert!(t.contains("\"expert_n\":400,\"expert_n_vram\":390"), "{t}");
        assert!(t.contains("\"predicted_per_second\""), "{t}");
    }

    #[test]
    fn progress_is_a_top_level_sse_field() {
        let p = Progress { total: 100, cache: 40, processed: 70, time_ms: 12.5 };
        assert_eq!(progress_chunk("HEAD", &p),
            "data: HEAD,\"choices\":[],\"prompt_progress\":{\"total\":100,\"cache\":40,\"processed\":70,\"time_ms\":12.5}}\n\n");
    }

    #[test]
    fn progress_is_strictly_increasing() {
        assert!(progress_advances(None, 0));
        assert!(progress_advances(Some(0), 1));
        assert!(!progress_advances(Some(1), 1));
        assert!(!progress_advances(Some(2), 1));
    }

    #[test]
    fn progress_callback_keeps_the_original_cache() {
        let (tx, rx) = channel();
        let sh = Arc::new(Shared::new("x".into(), 0, vec![], None, vec![], false, Default::default()));
        assert_eq!(sh.prompt(), "null");
        sh.takes(2, 100);
        let mut f = progress_callback(sh.clone(), 2, Some(tx), 100, None, 5000.0, Instant::now());
        f(40, 40, true);
        f(40, 50, true); // too soon for the client, but /stats has it
        assert!(sh.prompt().starts_with("[50,100,40,50"), "{}", sh.prompt());
        std::thread::sleep(super::NEWS);
        f(50, 70, true);
        match (rx.try_recv().unwrap(), rx.try_recv().unwrap()) {
            (Event::Progress(a), Event::Progress(b)) => {
                assert_eq!((a.total, a.cache, a.processed), (100, 40, 40));
                assert_eq!((b.total, b.cache, b.processed), (100, 40, 70));
            }
            _ => panic!("expected progress events"),
        }
        sh.lanes[2].doing.store(super::IDLE, super::SeqCst);
        assert_eq!(sh.prompt(), "null");
    }

    fn report(finish: &'static str) -> Report {
        Report { finish, prompt: 1, cached: 0, written: 2, thought: 0, drafted: 0, accepted: 0, experts: 0, there: 0, read_ms: 0.0, write_ms: 0.0 }
    }

    fn chat_response(events: Vec<Event>, stream: bool) -> String {
        use super::{streamed, whole, Request};
        use crate::json::J;
        use std::io::Read;
        use std::net::{TcpListener, TcpStream};
        use std::thread;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let (tx, rx) = channel();
        let request = Request { method: "POST".into(), path: "/v1/chat/completions".into(), query: String::new(), origin: None, host: "localhost".into(), bearer: None, cookie: String::new(), keep: false, body: vec![] };
        let handle = thread::spawn(move || {
            let (mut server, _) = listener.accept().unwrap();
            if stream { streamed(&mut server, &request, &J::Obj(vec![]), &rx, "id", 1, "m").unwrap(); }
            else { whole(&mut server, &request, &rx, "id", 1, "m").unwrap(); }
        });
        let mut client = TcpStream::connect(address).unwrap();
        for e in events { let _ = tx.send(e); }
        drop(tx);
        let mut bytes = vec![];
        client.read_to_end(&mut bytes).unwrap();
        handle.join().unwrap();
        String::from_utf8(bytes).unwrap()
    }

    #[test] fn whole_response_drops_an_unfinished_call() {
        use crate::json::J;
        use crate::prompt::Piece;
        let response = chat_response(vec![
            Event::Piece(Piece::CallDelta { name: Some("f".into()), args: "{".into(), end: false }),
            Event::Done(report("length")),
        ], false);
        let body = response.split("\r\n\r\n").nth(1).unwrap();
        let j = J::parse(body).unwrap();
        assert!(j.get("choices").unwrap().arr()[0].get("message").unwrap().get("tool_calls").is_none());
    }

    #[test] fn whole_response_keeps_a_named_end_call_on_length() {
        use crate::json::J;
        use crate::prompt::Piece;
        let response = chat_response(vec![
            Event::Piece(Piece::CallDelta { name: Some("f".into()), args: "{}".into(), end: true }),
            Event::Done(report("length")),
        ], false);
        let body = response.split("\r\n\r\n").nth(1).unwrap();
        let j = J::parse(body).unwrap();
        let calls = j.get("choices").unwrap().arr()[0].get("message").unwrap().get("tool_calls").unwrap().arr();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].get("function").unwrap().get("arguments").unwrap().str(), Some("{}"));
    }

    #[test] fn streamed_named_end_advances_the_index() {
        use crate::json::J;
        use crate::prompt::Piece;
        let response = chat_response(vec![
            Event::Piece(Piece::CallDelta { name: Some("f".into()), args: "{}".into(), end: true }),
            Event::Piece(Piece::CallDelta { name: Some("g".into()), args: "{}".into(), end: true }),
            Event::Done(report("length")),
        ], true);
        let mut calls = vec![];
        for line in response.lines().filter_map(|l| l.strip_prefix("data: ")) {
            if line == "[DONE]" { continue; }
            let c = J::parse(line).unwrap();
            for choice in c.get("choices").unwrap().arr() {
                if let Some(tool_calls) = choice.get("delta").and_then(|d| d.get("tool_calls")) { calls.extend(tool_calls.arr().iter().cloned()); }
            }
        }
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].get("index").and_then(|x| x.num()), Some(0.0));
        assert_eq!(calls[1].get("index").and_then(|x| x.num()), Some(1.0));
        assert!(calls.iter().all(|c| c.get("end").is_some_and(|e| e.is_true())));
    }
    #[test]
    fn progress_callback_accumulates_processing_time() {
        let (tx, rx) = channel();
        let sh = Arc::new(Shared::new("x".into(), 0, vec![], None, vec![], false, Default::default()));
        // `before` represents earlier multi-slot portions; queue time is not an input.
        let mut first_portion = progress_callback(sh.clone(), 0, Some(tx.clone()), 100, None, 5000.0, Instant::now());
        first_portion(40, 40, true);
        let first = match rx.try_recv().unwrap() { Event::Progress(p) => p, _ => panic!("expected progress event") };
        assert!(first.time_ms >= 5000.0);
        std::thread::sleep(super::NEWS);
        // The next portion starts with the accumulated processing time, not with request arrival.
        let mut next_portion = progress_callback(sh, 0, Some(tx), 100, None, first.time_ms, Instant::now());
        next_portion(40, 60, false); // an estimate: not for the client
        assert!(rx.try_recv().is_err());
        next_portion(40, 70, true);
        let second = match rx.try_recv().unwrap() { Event::Progress(p) => p, _ => panic!("expected progress event") };
        assert!(second.time_ms >= first.time_ms);
    }

    #[test]
    fn tailscale_https_origin() {
        let ok = |host, origin| welcome(host, origin, &[], Some("node.example")).is_ok();
        assert!(ok("NODE.example", None));
        assert!(ok("node.example:443", Some("https://node.example")));
        assert!(!ok("node.example", Some("http://node.example")));
        assert!(!ok("node.example:8080", None));
        assert!(!ok("node.example", Some("https://unrelated.example")));
        assert!(!ok("localhost", Some("https://node.example")));
        assert!(!ok("node.example.other", None));
    }

    #[test]
    fn only_this_pc_and_trusted_names() {
        let mine = ["llm.lan".to_string()];
        let ok = |h: &str, o: Option<&str>| welcome(h, o, &mine, None).is_ok();
        for h in ["127.0.0.1:8083", "localhost", "LOCALHOST:8083", "[::1]:8083", "192.168.1.5:8080", "[fe80::1]:8080", "llm.lan:8080"] { assert!(ok(h, None), "{h}"); }
        for h in ["", "evil.example:8083", "127.0.0.1.evil.example", "localhost.evil.example", "1.2.3", "[evil]", "x.llm.lan"] { assert!(!ok(h, None), "{h}"); }
        for o in ["http://localhost:3000", "http://127.0.0.1", "https://llm.lan"] { assert!(ok("127.0.0.1:8083", Some(o)), "{o}"); }
        for o in ["https://evil.example", "null", "http://192.168.1.5:8080", "http://6.6.6.6"] { assert!(!ok("127.0.0.1:8083", Some(o)), "{o}"); }
        assert!(welcome("llm.lan", None, &[], None).is_err());
    }
    #[test]
    fn with_a_key_only_who_sends_it() {
        use std::io::{Read, Write};
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let at = l.local_addr().unwrap();
        let (tx, _rx) = channel();
        let mut sh = Shared::new("x".into(), 0, vec![], None, vec![at.port()], false, Default::default());
        sh.key = crate::key::Held::new(Some(crate::key::Key::new("the-right-key".into()).unwrap()));
        super::listen(l, Arc::new(sh), tx, None).unwrap();
        let ask = |method: &str, path: &str, more: &str| {
            let mut s = std::net::TcpStream::connect(at).unwrap();
            write!(s, "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n{more}Content-Length: 2\r\nConnection: close\r\n\r\n{{}}").unwrap();
            let mut t = String::new();
            s.read_to_string(&mut t).unwrap();
            t[9..12].parse::<u16>().unwrap()
        };
        let right = "Authorization: Bearer the-right-key\r\n";
        for (method, path, with) in [("GET", "/v1/models", 200), ("GET", "/models", 200), ("GET", "/stats", 200), ("GET", "/metrics", 200), ("GET", "/props", 200), ("POST", "/_pyroclast/lan", 400), ("POST", "/slots/0", 503), ("GET", "/nothing", 404)] {
            assert_eq!((ask(method, path, ""), ask(method, path, right)), (401, with), "{path}");
        }
        for x in ["Authorization: Bearer the-wrong-key\r\n", "Authorization: Basic the-right-key\r\n", "Cookie: key=the-right-key\r\n"] { assert_eq!(ask("POST", "/v1/chat/completions", x), 401, "{x}"); }
        assert_eq!((ask("GET", "/health", ""), ask("OPTIONS", "/v1/chat/completions", "Origin: http://localhost:3000\r\n")), (503, 204)); // it is still loading
        // a new key while it runs: only for who knows the old one, not for other web pages, and from the next request on
        let change = |more: &str, body: &str| {
            let mut s = std::net::TcpStream::connect(at).unwrap();
            write!(s, "POST /_pyroclast/key HTTP/1.1\r\nHost: 127.0.0.1\r\n{more}Content-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
            let mut t = String::new();
            s.read_to_string(&mut t).unwrap();
            t[9..12].parse::<u16>().unwrap()
        };
        let (new, next) = ("{\"key\":\"the-new-key\"}", "Authorization: Bearer the-new-key\r\n");
        assert_eq!((change("", new), change(next, new), change(&format!("{right}Origin: http://localhost:3000\r\n"), new), change(right, "{}"), change(right, "{\"key\":\"two words\"}")), (401, 401, 403, 400, 400));
        assert_eq!((change(right, new), ask("GET", "/stats", right), ask("GET", "/stats", next)), (200, 401, 200));
        assert_eq!((change(next, "{\"key\":\"\"}"), ask("GET", "/stats", "")), (200, 200)); // none any more
    }
    #[test]
    fn who_is_refused_fills_no_memory() {
        use super::{heard, read_head};
        use std::io::{BufReader, Write};
        let key = crate::key::Key::new("the-right-key".into()).unwrap();
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let mut c = std::net::TcpStream::connect(l.local_addr().unwrap()).unwrap();
        let mut r = BufReader::new(l.accept().unwrap().0);
        let right = "Authorization: Bearer the-right-key\r\n";
        // all on one connection: what is thrown away must not be taken for the next request
        for (line, host, more, kept) in [
            ("POST /v1/chat/completions", "127.0.0.1", right, true), ("POST /v1/chat/completions", "127.0.0.1", "", false),
            ("POST /v1/chat/completions", "127.0.0.1", "Authorization: Bearer the-wrong-key\r\n", false), ("POST /v1/chat/completions", "evil.example", right, false),
            ("GET /health", "127.0.0.1", "", false), ("OPTIONS /v1/chat/completions", "127.0.0.1", "", false), ("POST /slots/0", "127.0.0.1", right, true),
        ] {
            write!(c, "{line} HTTP/1.1\r\nHost: {host}\r\n{more}Content-Length: 5\r\n\r\nhello").unwrap();
            let (mut q, body) = read_head(&mut r).unwrap().unwrap();
            let keep = heard(&q, &[], None, Some(&key));
            body.read(&mut r, &mut q, keep).unwrap();
            assert_eq!((format!("{} {}", q.method, q.path).as_str(), q.body.as_slice()), (line, if kept { &b"hello"[..] } else { b"" }), "{host} {more}");
        }
    }
    #[test]
    fn slow_clients_keep_nobody_out() {
        use std::io::{Read, Write};
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let at = l.local_addr().unwrap();
        let (tx, _rx) = channel();
        super::listen(l, Arc::new(Shared::new("x".into(), 0, vec![], None, vec![at.port()], false, Default::default())), tx, None).unwrap();
        // one never ends its head, the next never ends its body
        let _slow: Vec<_> = (0..super::MAX_CONNECTIONS).map(|i| {
            let mut s = std::net::TcpStream::connect(at).unwrap();
            s.write_all(if i % 2 == 0 { b"GET /health HTTP/1.1\r\nX: " } else { b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 9\r\n\r\n{" }).unwrap();
            s
        }).collect();
        for _ in 0..3 {
            let mut s = std::net::TcpStream::connect(at).unwrap();
            let mut t = String::new();
            let _ = s.write_all(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n").and_then(|_| s.read_to_string(&mut t));
            assert!(t.starts_with("HTTP/1.1 503"), "{t:?}"); // it is still loading
        }
    }
    #[test]
    fn only_who_still_waits_gives_way() {
        use super::{Seats, MAX_CONNECTIONS};
        use std::io::Read;
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let pair = || { let c = std::net::TcpStream::connect(l.local_addr().unwrap()).unwrap(); (c, l.accept().unwrap().0) };
        let seats = Arc::new(Seats::default());
        let mut all: Vec<_> = (0..MAX_CONNECTIONS).map(|_| { let (c, s) = pair(); let seat = seats.take(&s).unwrap(); (c, s, seat) }).collect();
        assert!(all.iter().all(|x| x.2.served()));
        let (_c, new) = pair();
        assert!(seats.take(&new).is_none()); // all of them are being answered
        all[7].2.waits();
        all[3].2.waits();
        let seat = seats.take(&new).unwrap();
        assert_eq!(all[7].0.read(&mut [0]).unwrap(), 0); // the one that has waited longer
        assert!(!all[7].2.served() && all[3].2.served() && seat.served());
        drop(all.remove(7)); // it has no place any more that it could give back
        assert!(seats.take(&new).is_none());
        drop(seat);
        assert!(seats.take(&new).is_some());
    }
    #[test]
    fn the_network_port_exists_only_while_it_is_on() {
        use std::sync::atomic::Ordering::SeqCst;
        let ip = std::net::Ipv4Addr::new(127, 0, 0, 2); // this PC as well, so that no firewall asks
        let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let (tx, _rx) = channel();
        let sh = Arc::new(Shared::new("x".into(), 0, vec![], None, vec![port], false, Default::default()));
        let there = |port: u16| std::net::TcpStream::connect_timeout(&(ip, port).into(), std::time::Duration::from_millis(500)).is_ok();
        let way = |ip: std::net::Ipv4Addr, port| Some(Way { ip, port });
        let all = Some(Way::default());
        for _ in 0..2 {
            super::switch_doors(&sh, &tx, all, || vec![ip]).unwrap();
            super::switch_doors(&sh, &tx, all, || vec![ip]).unwrap();
            assert!(there(port) && sh.open.load(SeqCst));
            super::switch_doors(&sh, &tx, None, || vec![ip]).unwrap();
            assert!(!there(port) && !sh.open.load(SeqCst));
        }
        assert!(super::switch_doors(&sh, &tx, all, Vec::new).is_err() && !sh.open.load(SeqCst));
        // to another port and back, without closing it in between
        let taken = std::net::TcpListener::bind((ip, 0)).unwrap();
        let another = std::net::TcpListener::bind((ip, 0)).unwrap().local_addr().unwrap().port();
        super::switch_doors(&sh, &tx, way(ip, Some(another)), || vec![ip]).unwrap();
        assert!(there(another) && !there(port));
        super::switch_doors(&sh, &tx, all, || vec![ip]).unwrap();
        assert!(!there(another) && there(port));
        // what does not work leaves everything as it was
        for bad in [way(ip, Some(taken.local_addr().unwrap().port())), way(std::net::Ipv4Addr::new(192, 0, 2, 1), None)] {
            assert!(super::switch_doors(&sh, &tx, bad, || vec![ip]).is_err() && there(port) && sh.open.load(SeqCst));
        }
        assert_eq!(sh.lan.as_ref().unwrap().lock().unwrap().way, Way::default());
        super::switch_doors(&sh, &tx, None, || vec![ip]).unwrap();
        let bound = Arc::new(Shared::new("x".into(), 0, vec![], None, vec![port], true, Default::default())); // --bind 0.0.0.0
        assert!(super::switch_lan(&bound, &tx, None).is_err() && super::switch_lan(&bound, &tx, all).is_err() && bound.open.load(SeqCst));
    }
    #[test]
    fn where_other_devices_may_come_in() {
        let ask = |t: &str| Way::asked(&J::parse(t).unwrap(), 8083);
        assert_eq!((ask("{}").unwrap(), ask(r#"{"bind":"0.0.0.0","port":8083}"#).unwrap()), (Way::default(), Way::default()));
        let w = ask(r#"{"bind":"192.168.1.5","port":8099}"#).unwrap();
        assert_eq!((w.json(8083), w.port), ("\"lan_bind\":\"192.168.1.5\",\"lan_port\":8099".into(), Some(8099)));
        for bad in [r#"{"port":0}"#, r#"{"port":65536}"#, r#"{"port":80.5}"#, r#"{"port":-1}"#, r#"{"port":"x"}"#, r#"{"bind":""}"#, r#"{"bind":"::"}"#, r#"{"bind":"pc.lan"}"#] { assert!(ask(bad).is_err(), "{bad}"); }
    }
    /// What compose.yaml's healthcheck asks, word for word: it reads the number in the first line.
    #[test]
    fn not_healthy_while_the_model_loads() {
        use std::io::{Read, Write};
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let at = l.local_addr().unwrap();
        let (tx, _rx) = channel();
        super::listen(l, Arc::new(Shared::new("x".into(), 0, vec![], None, vec![at.port()], false, Default::default())), tx, None).unwrap();
        let mut s = std::net::TcpStream::connect(at).unwrap();
        s.write_all(b"GET /health HTTP/1.0\r\nHost: localhost\r\n\r\n").unwrap();
        let mut all = String::new();
        s.read_to_string(&mut all).unwrap(); // ends, because the server closes after HTTP/1.0
        assert_eq!(all.split_whitespace().nth(1), Some("503"), "{all}");
    }

    /// Parse a JSON body, apply append_system, return the result. Reduces test boilerplate.
    fn parse_and_append(body: &str, extra: &str) -> Result<super::J, String> {
        let mut b = super::J::parse(body).map_err(|e| e.to_string())?;
        super::append_system(&mut b, extra)?;
        Ok(b)
    }

    #[test]
    fn system_append_insertion_and_noop() {
        use super::J;
        let extra = "VIBE CONTRACT";

        // No system message → prepend one
        let r = parse_and_append(r#"{"messages":[{"role":"user","content":"hi"}]}"#, extra).unwrap();
        let m = r.get("messages").unwrap().arr();
        assert_eq!(m.len(), 2, "no-system: prepends");
        assert_eq!(m[0].get("role").and_then(J::str), Some("system"));
        assert_eq!(m[0].get("content").and_then(J::str), Some("VIBE CONTRACT"));

        // Empty messages, non-object body, and missing messages key → no-op (body unchanged).
        // Empty messages are rejected later by prompt::build() with the standard 400.
        for (label, body) in [
            ("empty-messages", r#"{"messages":[]}"#),
            ("non-object", r#""just a string""#),
            ("no-messages-key", r#"{"model":"test"}"#),
        ] {
            let before = J::parse(body).unwrap();
            let after = parse_and_append(body, extra).unwrap();
            assert_eq!(before.sorted(), after.sorted(), "{label}: body unchanged");
        }
    }

    #[test]
    fn system_append_content_and_keys() {
        use super::J;
        let extra = "VIBE CONTRACT";

        // Existing string system message → append with \n\n separator
        let r = parse_and_append(r#"{"messages":[{"role":"system","content":"base"},{"role":"user","content":"hi"}]}"#, extra).unwrap();
        let m = r.get("messages").unwrap().arr();
        assert_eq!(m.len(), 2, "string-system: appends");
        assert_eq!(m[0].get("content").and_then(J::str), Some("base\n\nVIBE CONTRACT"));

        // Explicit null content → replaced with the text (J::get filters null)
        let r = parse_and_append(r#"{"messages":[{"role":"system","content":null},{"role":"user","content":"hi"}]}"#, extra).unwrap();
        let m = r.get("messages").unwrap().arr();
        assert_eq!(m[0].get("content").and_then(J::str), Some("VIBE CONTRACT"), "null-content: replaced");

        // Duplicate messages keys → last-key-wins (matching J::get)
        let r = parse_and_append(r#"{"messages":[],"messages":[{"role":"user","content":"hi"}]}"#, extra).unwrap();
        let m = r.get("messages").unwrap().arr();
        assert_eq!(m.len(), 2, "dup-messages: last key wins");
        assert_eq!(m[0].get("role").and_then(J::str), Some("system"));

        // Duplicate content keys → last-key-wins
        let r = parse_and_append(r#"{"messages":[{"role":"developer","content":"a","content":"b"},{"role":"user","content":"hi"}]}"#, extra).unwrap();
        let m = r.get("messages").unwrap().arr();
        assert_eq!(m[0].get("content").and_then(J::str), Some("b\n\nVIBE CONTRACT"), "dup-content: last key wins");

        // Unsupported content type (number) → returns error
        let mut bad = J::parse(r#"{"messages":[{"role":"system","content":42},{"role":"user","content":"hi"}]}"#).unwrap();
        assert!(super::append_system(&mut bad, extra).is_err(), "unsupported-type: errors");
    }

    #[test]
    fn system_append_array_separators() {
        use super::J;
        let extra = "VIBE CONTRACT";

        // Table-driven: (label, content JSON, expected last part text, expected part count)
        // All use a developer/system message with array content.
        let cases: &[(&str, &str, &str, usize)] = &[
            // Developer role, array with text part → separator added
            ("developer-array", r#"[{"type":"text","text":"base"}]"#, "\n\nVIBE CONTRACT", 2),
            // Last part ends with newline → no extra separator
            ("newline-present", r#"[{"type":"text","text":"base\n"}]"#, "VIBE CONTRACT", 2),
            // Bare string in array → renders as-is, needs separator
            ("bare-string", r#"["base"]"#, "\n\nVIBE CONTRACT", 2),
            // Empty text part after non-empty → scan backward, needs separator
            ("empty-after", r#"[{"type":"text","text":"base"},{"type":"text","text":""}]"#, "\n\nVIBE CONTRACT", 3),
            // Missing "text" field renders as empty → scan continues to "base", needs separator
            ("missing-text", r#"[{"type":"text","text":"base"},{"type":"text"}]"#, "\n\nVIBE CONTRACT", 3),
            // Null "text" field renders as empty → scan continues to "base", needs separator
            ("null-text", r#"[{"type":"text","text":"base"},{"type":"text","text":null}]"#, "\n\nVIBE CONTRACT", 3),
            // Null part (non-object) renders as empty → scan continues, needs separator
            ("null-part", r#"["base",null]"#, "\n\nVIBE CONTRACT", 3),
            // Number part (non-object) renders as empty → scan continues, needs separator
            ("number-part", r#"["base",42]"#, "\n\nVIBE CONTRACT", 3),
            // Trailing reasoning part → scan backward past it, needs separator
            ("reasoning-after", r#"[{"type":"text","text":"base"},{"type":"reasoning","text":"..."}]"#, "\n\nVIBE CONTRACT", 3),
            // Only empty/reasoning parts → no separator needed
            ("only-empty", r#"[{"type":"text","text":""},{"type":"reasoning","text":"..."}]"#, "VIBE CONTRACT", 3),
        ];

        for (label, content_json, expected_text, expected_count) in cases {
            let body = format!(r#"{{"messages":[{{"role":"developer","content":{content_json}}},{{"role":"user","content":"hi"}}]}}"#);
            let r = parse_and_append(&body, extra).unwrap();
            let parts = r.get("messages").unwrap().arr()[0].get("content").unwrap().arr();
            assert_eq!(parts.len(), *expected_count, "{label}: part count");
            let last_text = parts.last().unwrap().get("text").and_then(J::str);
            assert_eq!(last_text, Some(*expected_text), "{label}: last part text");
        }
    }
}
