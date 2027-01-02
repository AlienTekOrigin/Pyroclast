// Watches the engine on our port, whoever started it: /health and /stats a few times per second while a
// page is open, now and then otherwise. The last speeds of every model are kept in logs/speeds.json, what it has done so far in logs/history.json.
use super::keeper::{self, Phase};
use super::history::{self, Counted, History};
use super::insight::{self, Facts, Log};
use super::sensors::{self, Now, Sensors};
use super::Ui;
use crate::json::{q, J};
use crate::server::Way;
use std::collections::{HashMap, VecDeque};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::atomic::Ordering::SeqCst;
use std::time::{Duration, Instant, SystemTime};

const GIB: f64 = (1u64 << 30) as f64;

/// GET on this PC. None if nobody answers in time.
pub fn ask(port: u16, path: &str) -> Option<String> { ask_with_key(port, path, None) }
fn ask_with_key(port: u16, path: &str, key: Option<&str>) -> Option<String> {
    let mut s = connect(port)?;
    s.set_read_timeout(Some(Duration::from_secs(3))).ok()?;
    let auth = key.map(|k| format!("Authorization: Bearer {k}\r\n")).unwrap_or_default();
    s.write_all(format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{auth}Connection: close\r\n\r\n").as_bytes()).ok()?;
    let mut b = vec![];
    let _ = s.take(1 << 20).read_to_end(&mut b);
    let text = String::from_utf8_lossy(&b);
    Some(text.split_once("\r\n\r\n").map_or(String::new(), |x| x.1.to_string()))
}
/// The answer to /health, if it is from Pyroclast.
pub fn ours(health: &str) -> Option<J> { J::parse(health).ok().filter(|h| h.get("engine").and_then(J::str) == Some("pyroclast")) }
pub fn connect(port: u16) -> Option<TcpStream> { TcpStream::connect_timeout(&SocketAddr::from(([127, 0, 0, 1], port)), Duration::from_millis(300)).ok() }

fn post_engine(port: u16, path: &str, body: String, key: Option<&str>) -> Result<String, String> {
    let mut s = connect(port).ok_or("No model is running.")?;
    s.set_read_timeout(Some(Duration::from_secs(3))).ok();
    s.set_write_timeout(Some(Duration::from_secs(3))).ok();
    let auth = key.map(|k| format!("Authorization: Bearer {k}\r\n")).unwrap_or_default();
    s.write_all(format!("POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{auth}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).as_bytes()).map_err(|e| e.to_string())?;
    let mut b = vec![];
    let _ = s.take(1 << 20).read_to_end(&mut b);
    let text = String::from_utf8_lossy(&b);
    let (head, body) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
    let code = head.lines().next().and_then(|l| l.split_whitespace().nth(1)).and_then(|x| x.parse::<u16>().ok()).unwrap_or(0);
    if code == 200 { return Ok(body.to_string()); }
    let why = J::parse(body).ok().and_then(|j| j.get("error").and_then(|e| e.get("message").and_then(J::str).or_else(|| e.str()).map(str::to_owned))).unwrap_or_else(|| format!("The engine did not accept the request ({code})."));
    Err(why)
}

/// Asks the running engine to open or close LAN access. Only the UI process on this PC can call this.
pub fn set_lan(ui: &Ui, way: Option<Way>) -> Result<(), String> {
    let body = way.map_or("{\"on\":false}".into(), |w| format!("{{\"on\":true,\"bind\":\"{}\",\"port\":{}}}", w.ip, w.port.map_or("null".into(), |p| p.to_string())));
    post_engine(ui.engine[0], "/_pyroclast/lan", body, ui.api_key().as_deref())?;
    let mut s = ui.seen.lock().unwrap();
    (s.lan, s.way, s.switched) = (way.is_some(), way.unwrap_or(s.way), s.switched + 1);
    Ok(())
}

/// Rotate the running engine's key without reloading its model.
pub fn set_api_key(ui: &Ui, key: Option<String>) -> Result<(), String> {
    let body = format!("{{\"api_key\":{}}}", q(key.as_deref().unwrap_or("")));
    match post_engine(ui.engine[0], "/_pyroclast/api-key", body, ui.api_key().as_deref()) {
        Ok(_) => Ok(()),
        Err(why) if why == "not found" => Err("This engine does not support live API-key changes. Restart it once with the new Pyroclast, then try again.".into()),
        Err(why) if why == "missing or invalid API key" => Err("The running engine rejected the key known by this page. Restart it once with the new Pyroclast, or correct the key in its launcher.".into()),
        Err(why) => Err(why),
    }
}

/// The last speeds of a model. `read`: new tokens, all tokens of the prompt, seconds; `write`: tokens, tokens per second; `long`: reading
/// speed of the last prompt with 1,000 or more new tokens; with several agents, who write between its portions, that of the portions.
#[derive(Clone, Default, PartialEq, Debug)]
pub struct Speeds { pub read: Option<(f64, f64, f64)>, pub write: Option<(f64, f64)>, pub long: f64 }
impl Speeds {
    fn from(j: &J) -> Speeds {
        let list = |k: &str| j.get(k).map_or(vec![], |a| a.arr().iter().filter_map(J::num).collect::<Vec<f64>>());
        Speeds { read: match list("read")[..] { [a, b, c] => Some((a, b, c)), _ => None }, write: match list("write")[..] { [a, b] => Some((a, b)), _ => None }, long: j.get("read_speed").and_then(J::num).unwrap_or(0.0) }
    }
    fn json(&self) -> String {
        format!("{{\"read\": {}, \"write\": {}, \"read_speed\": {}}}", self.read.map_or("null".into(), |r| format!("[{}, {}, {}]", r.0, r.1, r.2)), self.write.map_or("null".into(), |w| format!("[{}, {}]", w.0, w.1)), self.long)
    }
    /// From the numbers the server reports about its last answer. A follow-up of a few tokens says nothing about the speed.
    fn add(&mut self, t: &J, alone: bool) {
        let n = |k: &str| t.get(k).and_then(J::num).unwrap_or(0.0);
        let (new, sec, wrote) = (n("prompt_n"), (n("prompt_ms") / 10.0).round() / 100.0, n("predicted_n"));
        if new >= 20.0 || self.read.is_none() && new > 0.0 { self.read = Some((new, new + n("cache_n"), sec)); }
        if alone && new >= 1000.0 && n("prompt_ms") > 0.0 { self.long = new / n("prompt_ms") * 1000.0; }
        if wrote >= 20.0 { self.write = Some((wrote, n("predicted_per_second"))); }
    }
}
const SPEEDS: &str = "speeds.json";
const HISTORY: &str = "history.json";
/// What is kept of all models in one of these files, or None if it cannot be read just now.
fn kept(ui: &Ui, file: &str) -> Option<Vec<(String, J)>> {
    match std::fs::read_to_string(ui.root.join("logs").join(file)) {
        Ok(t) => match J::parse(&t) { Ok(J::Obj(o)) => Some(o), _ => None },
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Some(vec![]),
        Err(_) => None,
    }
}
pub fn speeds(ui: &Ui) -> HashMap<String, Speeds> { kept(ui, SPEEDS).unwrap_or_default().iter().map(|(k, v)| (k.clone(), Speeds::from(v))).collect() }
fn done_so_far(ui: &Ui, name: &str) -> History { kept(ui, HISTORY).unwrap_or_default().iter().find(|x| x.0 == name).map_or(History::default(), |x| History::from(&x.1)) }
fn keep(ui: &Ui, file: &str, name: &str, json: &str) {
    let (Some(mut all), Ok(new)) = (kept(ui, file), J::parse(json)) else { return };
    if let Some(x) = all.iter_mut().find(|x| x.0 == name) { x.1 = new; } else { all.push((name.into(), new)); }
    let _ = std::fs::create_dir_all(ui.root.join("logs"));
    let _ = super::settings::replace(&ui.root.join("logs").join(file), &J::Obj(all).python());
}

#[derive(Clone, Default)]
pub struct Agent { slot: usize, state: String, prompt: usize, read: usize, written: usize, speed: f64 }
/// Time and tokens so far, for the speed right now.
type Marks = VecDeque<(f64, f64)>;
/// Tokens per second over the last 1.5 seconds.
fn pace(k: &Marks) -> f64 {
    let Some(&end) = k.back() else { return 0.0 };
    let from = k.iter().take(k.len() - 1).find(|x| end.0 - x.0 <= 1.6).or(k.iter().rev().nth(1));
    from.filter(|a| end.0 > a.0).map_or(0.0, |a| ((end.1 - a.1) / (end.0 - a.0)).max(0.0))
}
/// The same once there is almost a second of it: two numbers right after the start say little.
fn steady(k: &Marks) -> Option<f64> { k.front().zip(k.back()).filter(|(a, b)| b.0 - a.0 >= 0.9).map(|_| pace(k)) }
fn mark(k: &mut Marks, now: f64, tokens: f64) { if k.back().is_some_and(|b| b.1 > tokens) { k.clear(); } if k.len() >= 40 { k.pop_front(); } k.push_back((now, tokens)); }

/// What is known about the engine on our port. `name` and `last` stay when it has gone.
#[derive(Default)]
pub struct Seen {
    pub up: bool, pub ready: bool, pub name: String, version: String, sees: bool, ctx: usize, fit: usize, experts: usize,
    doing: &'static str, began: Option<Instant>, first: f64, total: f64, active: usize, queued: usize, slots: usize, agents: Vec<Agent>,
    prompt: Option<[f64; 4]>, // of the one being read: tokens known, all, known from before, milliseconds so far
    knows: Marks, // seconds and tokens of that prompt, for its speed right now
    marks: Marks, paces: HashMap<usize, Marks>, raw: Option<J>, last: Speeds, chat: usize,
    pc: Pc,
    /// which process `log` and `from` are about; `mine`: it has given our logs folder its lines
    pid: Option<u32>, mine: bool,
    /// a script or a terminal started it, but from this very program: then the page may stop it too
    same: bool, from: Option<SystemTime>, log: Log,
    lan: bool, lan_control: bool, way: Way,
    /// How often this page has switched `lan`: a status asked for before that is out of date.
    switched: u32,
    prompts: (f64, f64), // tokens read, and tokens that were still there
    most: f64, least: f64, // bytes: the most it had on the card, the least it had in RAM as graphics memory
    count: Option<(f64, f64)>, // /stats "read": tokens and milliseconds so far
    quick: Option<f64>, // a prompt that was read between two looks
    past: VecDeque<Past>, // the last minute
    learnt: Option<Learnt>,
    storage: Option<[f64; 3]>, token_time: Option<[f64; 5]>, history: History,
}
/// Which experts the chats use, if the engine counts that: see src/habit.rs. `fire`: four numbers for every layer, none above `experts`.
#[derive(Clone, PartialEq, Debug)]
struct Learnt { tokens: f64, experts: usize, there: Option<[f64; 2]>, fire: Vec<[usize; 4]> }
impl Learnt {
    fn of(j: &J) -> Option<Learnt> {
        let experts = j.get("experts")?.num()? as usize;
        let fire = j.get("fire")?.arr().iter().map(|l| <[usize; 4]>::try_from(l.arr().iter().filter_map(J::num).map(|x| x as usize).collect::<Vec<_>>()).ok().filter(|l| l.iter().all(|&x| x <= experts))).collect::<Option<Vec<_>>>()?;
        if experts == 0 || fire.is_empty() || fire.len() > 1000 { return None; }
        let there = j.get("there").and_then(|t| <[f64; 2]>::try_from(t.arr().iter().filter_map(J::num).collect::<Vec<_>>()).ok());
        Some(Learnt { tokens: j.get("tokens")?.num()?, experts, there, fire })
    }
    fn json(&self) -> String {
        let fire: Vec<String> = self.fire.iter().map(|f| format!("[{},{},{},{}]", f[0], f[1], f[2], f[3])).collect();
        format!("{{\"tokens\":{:.0},\"experts\":{},\"there\":{},\"fire\":[{}]}}", self.tokens, self.experts, self.there.map_or("null".into(), |t| format!("[{:.3},{:.3}]", t[0], t[1])), fire.join(","))
    }
}
/// A moment. `read` and `write`: tokens per second, 0 if there was none; None: it was reading or writing, but the speed is not known yet.
struct Past { at: Instant, reads: bool, read: Option<f64>, write: Option<f64> }
/// What the PC's sensors said. `vram`: GiB in use and in all; `ram`: bytes free and in all; `energy`: Wh of the card so far.
#[derive(Clone, Default)]
struct Pc { now: Now, vram: Option<(f64, f64)>, ram: Option<(usize, usize)>, energy: f64 }
impl Seen {
    fn health(&mut self, h: &J) {
        let n = |k: &str| h.get(k).and_then(J::num).unwrap_or(0.0) as usize;
        let s = |k: &str| h.get(k).and_then(J::str).unwrap_or("").to_string();
        self.up = true;
        self.ready = s("status") == "ok";
        (self.version, self.sees, self.ctx, self.fit, self.experts) = (s("version"), h.get("vision").is_some_and(J::is_true), n("max_ctx"), n("vram_experts"), n("total_experts"));
        (self.lan, self.lan_control) = (h.get("lan").is_some_and(J::is_true), h.get("lan_control").is_some_and(J::is_true));
        self.way = Way::new(&s("lan_bind"), h.get("lan_port").and_then(J::num), 0).unwrap_or_default();
    }
    /// Takes /stats. Whether there are new last speeds.
    fn stats(&mut self, s: &J) -> bool {
        let n = |j: &J, k: &str| j.get(k).and_then(J::num).unwrap_or(0.0);
        let (now, total) = (n(s, "now"), n(s, "tokens_total"));
        (self.active, self.queued, self.slots) = (n(s, "active") as usize, n(s, "queued") as usize, n(s, "slots").max(1.0) as usize);
        let doing = if n(s, "decoding") > 0.0 { "writing" } else if self.active > 0 { "reading" } else { "idle" };
        if doing != self.doing {
            // with several agents a prompt between two answers is no new beginning
            if doing != "idle" && !(doing == "reading" && self.doing == "writing" && self.active > 1) { self.began = Some(Instant::now()); }
            self.know(pace(&self.marks)); // an answer of less than a second
            (self.doing, self.first) = (doing, total);
            self.marks.clear();
        }
        self.total = total;
        if let Some(c) = s.get("chat").and_then(J::num) { self.chat = c as usize; }
        self.learnt = s.get("learnt").and_then(Learnt::of);
        fn numbers<const N: usize>(s: &J, key: &str) -> Option<[f64; N]> { s.get(key).and_then(|v| v.arr().iter().filter_map(J::num).collect::<Vec<_>>().try_into().ok()) }
        (self.storage, self.token_time) = (numbers(s, "storage"), numbers(s, "token_time"));
        let before = std::mem::replace(&mut self.prompt, s.get("prompt").and_then(|p| <[f64; 4]>::try_from(p.arr().iter().filter_map(J::num).collect::<Vec<_>>()).ok()));
        self.follow(before);
        // reading is counted after every portion of a prompt, with one chat that is the whole prompt
        if let Some([tokens, ms]) = s.get("read").map(|r| r.arr().iter().filter_map(J::num).collect::<Vec<_>>()).as_deref() {
            let (new, took) = self.count.replace((*tokens, *ms)).map_or((0.0, 0.0), |c| (tokens - c.0, ms - c.1));
            // a follow-up of a few tokens says nothing about the speed
            if new >= 20.0 && took > 0.0 { let v = new / took * 1000.0; if self.slots > 1 && new >= 1000.0 { self.last.long = v; } if !self.know_read(v) && !self.past.back().is_some_and(|p| p.reads) { self.quick = Some(v); } }
        }
        if doing == "writing" { mark(&mut self.marks, now, total); }
        self.agents = s.get("agents").map_or(vec![], |a| a.arr().iter().map(|a| {
            let (slot, state, written) = (n(a, "slot") as usize, a.get("state").and_then(J::str).unwrap_or("idle").to_string(), n(a, "written"));
            let k = self.paces.entry(slot).or_default();
            if state == "writing" { mark(k, now, written); } else { k.clear(); }
            Agent { slot, speed: pace(k), state, prompt: n(a, "prompt") as usize, read: n(a, "read") as usize, written: written as usize }
        }).collect());
        let Some(last) = s.get("last").filter(|l| Some(*l) != self.raw.as_ref()) else { return false };
        self.raw = Some(last.clone());
        if s.get("chat").is_none() { self.chat = (n(last, "cache_n") + n(last, "prompt_n") + n(last, "predicted_n")) as usize; } // an older engine
        let before = self.last.clone();
        self.last.add(last, self.slots < 2);
        self.last != before
    }
    /// Follows the logs and the graphics memory of the process. `own`: we started it, so the logs in our folder are its.
    fn look(&mut self, root: &std::path::Path, pid: Option<u32>, from: Option<SystemTime>, own: bool) {
        if pid.is_some() && pid != self.pid {
            (self.pid, self.mine, self.log, self.most, self.least, self.raw, self.chat) = (pid, false, Log::default(), 0.0, f64::MAX, None, 0);
            self.same = pid.is_some_and(super::pc::is_us);
            self.past.clear();
            (self.count, self.quick) = (None, None);
            self.history.pause();
            self.knows.clear();
        }
        self.from = from;
        if pid.is_none() { return; }
        // somebody else's may be from this folder too (pyroclast.ps1): then its log is younger than it
        self.mine = self.mine || own || from.zip(std::fs::metadata(root.join("logs").join("server.log")).and_then(|m| m.modified()).ok()).is_some_and(|(f, m)| m + Duration::from_secs(2) >= f);
        if self.mine { self.log.follow(root); }
        if let Some((card, ram)) = self.pc.now.own.filter(|_| self.ready) { self.most = self.most.max(card); if ram > 0.0 { self.least = self.least.min(ram); } }
    }
    /// The last minute, for the picture of it.
    fn remember(&mut self) {
        while self.past.front().is_some_and(|p| p.at.elapsed() > Duration::from_secs(62)) { self.past.pop_front(); }
        let write = if self.doing == "writing" { steady(&self.marks) } else { Some(0.0) };
        if let Some(v) = write { self.know(v); }
        let reads = self.doing == "reading" || self.agents.iter().any(|a| a.state == "reading");
        let now = if reads { steady(&self.knows) } else { None };
        if let Some(v) = now { self.know_read(v); }
        let read = self.quick.take().or(if reads { now } else { Some(0.0) });
        self.past.push_back(Past { at: Instant::now(), reads, read, write });
    }
    /// Notes how far the prompt is. `before`: what was said of it last time. Its own clock counts, which stands still between two portions.
    fn follow(&mut self, before: Option<[f64; 4]>) {
        let Some([known, all, had, ms]) = self.prompt else { self.knows.clear(); return };
        if before.is_none_or(|b| b[1] != all || b[2] != had || b[3] > ms) { self.knows.clear(); } // another one
        if ms > 0.0 && self.knows.back().is_none_or(|k| ms / 1000.0 > k.0) { mark(&mut self.knows, ms / 1000.0, known); }
    }
    /// The beginning of an answer gets the speed that was measured over it.
    fn know(&mut self, v: f64) { for p in self.past.iter_mut().rev().take_while(|p| p.write.is_none()) { p.write = Some(v); } }
    /// The same for a prompt, or a portion of one. False if there was nothing without a speed.
    fn know_read(&mut self, v: f64) -> bool {
        let mut any = false;
        for p in self.past.iter_mut().rev().take_while(|p| p.read.is_none()) { p.read = Some(v); any = true; }
        any
    }
    /// The numbers for insight.rs.
    fn facts(&self) -> Facts {
        let left = self.pc.now.own.map_or(0.0, |(card, ram)| (self.most - card).min(ram - self.least.min(ram)) / GIB);
        Facts { left, hot: self.pc.now.hot, ram_free: self.pc.ram.map(|r| r.0 as f64 / GIB), fit: self.fit, experts: self.experts, step: self.log.step,
            wrote: self.total, read: self.prompts.0, kept: self.prompts.1, energy: self.pc.energy, peak: self.log.peak, card_free: self.pc.vram.map(|v| (v.1 - v.0).max(0.0)), wrote_last: self.last.write.is_some(), pictures: self.sees }
    }
    /// The process that is not our child but that we may stop.
    pub fn theirs(&self) -> Option<u32> { self.pid.filter(|_| self.up && self.same) }
    pub(super) fn process_id(&self) -> Option<u32> { self.pid }
    /// Another model: nothing of the one before holds any more.
    fn become_(&mut self, ui: &Ui, name: &str) {
        if self.name == name { return; }
        *self = Seen { name: name.into(), last: speeds(ui).remove(name).unwrap_or_default(), history: done_so_far(ui, name), pc: std::mem::take(&mut self.pc), ..Seen::default() };
    }
}

fn unix() -> f64 { SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64()) }
/// Seconds since this program started: the page's clock for the last minute.
fn since(t: Instant) -> f64 {
    static BEGAN: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    t.duration_since(*BEGAN.get_or_init(Instant::now)).as_secs_f64()
}

pub fn run(ui: &Ui) {
    since(Instant::now());
    let (mut n, mut sensed) = (0usize, None::<Instant>);
    let mut sensors = Sensors::new(ui.card.as_ref());
    // A script can replace the engine without starting this page. Keep the last
    // process identity through failed polls, and change keys only for a new process.
    // A key adopted before this thread started still carries its process identity.
    let (active_pid, active_process, active_known) = ui.active_process_snapshot();
    let active_pid = active_known.then_some(active_pid).flatten();
    let active_process = active_known.then_some(active_process).flatten();
    let (mut engine_pid, mut engine_process, mut key_ready, mut first_look) = (active_pid, active_process, active_pid.is_some(), true);
    loop {
        // A live Setup rotation can adopt a key before this thread saw the PID.
        let (shared_pid, shared_process, shared_known) = ui.active_process_snapshot();
        if !shared_known || shared_pid.is_none() {
            engine_pid = None;
            engine_process = None;
            key_ready = false;
        } else if shared_pid != engine_pid || shared_process != engine_process {
            engine_pid = shared_pid;
            engine_process = shared_process;
            key_ready = true;
        }
        let mut key_changed = false;
        let mut engine_lost = false;
        let watched = ui.asked.lock().unwrap().is_some_and(|t| t.elapsed() < Duration::from_secs(5));
        let (serial, own_pid) = { let o = ui.own.lock().unwrap(); (o.serial, matches!(o.phase, Phase::Loading | Phase::Ready).then_some(o.pid)) };
        let (ready, up, known, switched) = { let s = ui.seen.lock().unwrap(); (s.ready, s.up, s.pid, s.switched) };
        let port = ui.engine[0];
        let health = if n % 8 == 0 || !ready { Some(ask(port, "/health").and_then(|b| ours(&b))) } else { None };
        let healthy = matches!(&health, Some(Some(_)));
        let listener = sensors::listener(port);
        let listener_process = listener.and_then(sensors::process_start);
        // somebody else's engine: its process is the one that listens on the port
        let pid = own_pid.or_else(|| if !up && !healthy { None } else if known.is_some() && n % 8 != 0 { known } else { listener });
        if let Some(pid) = pid {
            let process = sensors::process_start(pid);
            let new_pid = engine_pid.is_none_or(|old| process_changed(old, engine_process.as_deref(), pid, process.as_deref()));
            if new_pid && (first_look || healthy) {
                engine_pid = Some(pid);
                engine_process = process;
                key_ready = false;
                if own_pid.is_some() {
                    ui.set_configured_api_key(pid);
                    key_ready = true;
                } else {
                    // A launcher writes start.json just after spawn. Keep the
                    // configured key as a temporary fallback and retry until
                    // the matching record can be read.
                    if ui.adopt_api_key(pid, true) {
                        key_ready = true;
                        key_changed = true;
                    }
                }
            } else if !key_ready && healthy {
                if own_pid.is_some() {
                    ui.set_configured_api_key(pid);
                    key_ready = true;
                } else if ui.adopt_api_key(pid, false) {
                    key_ready = true;
                    key_changed = true;
                }
            }
        }
        if first_look { first_look = false; }
        // On the first observation `seen.up` is not set yet. The health result
        // already tells us that the active key, not the saved setting, is needed.
        let key = if own_pid.is_none() && (healthy || up) { ui.active_api_key() } else { ui.api_key() };
        let stats = if ready || matches!(&health, Some(Some(h)) if h.get("status").and_then(J::str) == Some("ok")) { ask_with_key(port, "/stats", key.as_deref()).and_then(|b| J::parse(&b).ok()) } else { None };
        let metrics = if ready && n % 4 == 0 { ask_with_key(port, "/metrics", key.as_deref()) } else { None };
        let from = pid.and_then(sensors::started);
        let memory = ((watched || up) && sensed.is_none_or(|t| t.elapsed() > Duration::from_secs(1))).then(|| {
            let seconds = sensed.replace(Instant::now()).map_or(0.0, |t| t.elapsed().as_secs_f64().min(5.0));
            let now = sensors.read(pid);
            let wh = now.power.unwrap_or(0) as f64 * seconds / 3600.0;
            (Pc { now, vram: vram(ui), ram: crate::win::free_ram().zip(super::pc::total_ram()), energy: wh }, seconds)
        });
        let mut own = ui.own.lock().unwrap();
        let mut seen = ui.seen.lock().unwrap();
        if let Some((new, seconds)) = memory {
            // with several agents both may happen at once: then it counts as writing
            if up && matches!(seen.doing, "reading" | "writing") { let writing = seen.doing == "writing"; seen.history.sense(&new.now, writing, seconds); }
            seen.pc = Pc { energy: seen.pc.energy + if up { new.energy } else { 0.0 }, ..new };
        }
        // what was asked before a new start says nothing about the new engine
        if own.serial == serial {
            match &health {
                Some(Some(h)) => { let name = h.get("model").and_then(J::str).unwrap_or("").to_string(); let lan = (seen.switched != switched).then_some((seen.lan, seen.way)); seen.become_(ui, &name); seen.health(h); if let Some(l) = lan { (seen.lan, seen.way) = l; } }
                Some(None) => {
                    gone(&mut seen);
                    // A different listener is a replacement, not a failed poll.
                    engine_lost = engine_disappeared(up, engine_pid, engine_process.as_deref(), listener, listener_process.as_deref());
                }
                None if stats.is_none() => {
                    gone(&mut seen);
                    // A transient stats failure must not forget the active key.
                    engine_lost = engine_disappeared(up, engine_pid, engine_process.as_deref(), listener, listener_process.as_deref());
                }, // it answered before: ask for its health next time
                None => {}
            }
            if own.phase == Phase::Loading && seen.ready { own.phase = Phase::Ready; own.what.undo = None; }
            seen.look(&ui.root, pid, from, own_pid.is_some());
            // ours has ended and a script has started another one: what ours said last is of no interest any more
            if own.phase == Phase::Crashed && seen.up && pid.is_some_and(|p| p != own.pid) { own.phase = Phase::None; }
            if let Some(m) = metrics { let get = |k: &str| m.lines().find_map(|l| l.strip_prefix(k)?.trim().parse().ok()).unwrap_or(0.0); seen.prompts = (get("llamacpp:prompt_tokens_total "), get("llamacpp:prompt_tokens_cached_total ")); }
            let worked = stats.as_ref().and_then(Counted::of).is_some_and(|c| seen.history.count(c, unix()));
            let fresh = stats.is_some_and(|s| seen.stats(&s));
            seen.remember();
            let (name, last, done) = (seen.name.clone(), seen.last.clone(), worked.then(|| seen.history.json()));
            let foreign = seen.up && own.phase == Phase::None;
            let room = if seen.up && seen.ready { seen.ctx } else { 0 };
            let own_running = matches!(own.phase, Phase::Loading | Phase::Ready);
            drop((own, seen));
            // A foreign engine that ended must not leave the page's own API
            // protected by a key that belongs only to that process. Re-arm
            // discovery so a replacement engine is adopted on the next poll.
            if engine_lost && !own_running {
                ui.clear_active_api_key();
                engine_pid = None;
                engine_process = None;
                key_ready = false;
                key_changed = true;
            }
            super::connect::learned(ui, &name, room);
            if !name.is_empty() {
                if fresh { keep(ui, SPEEDS, &name, &last.json()); }
                if let Some(h) = done { keep(ui, HISTORY, &name, &h); }
            }
            if foreign { ui.remember(|k| if k.last.1 != name { k.last = (String::new(), name.clone()); }); }
        } else { drop((own, seen)); }
        if key_changed { super::connect::sync(ui); }
        n += 1;
        std::thread::sleep(Duration::from_millis(if watched { 350 } else { 2000 }));
    }
}
/// Whether two observations describe different processes, including PID reuse.
fn process_changed(old_pid: u32, old_process: Option<&str>, new_pid: u32, new_process: Option<&str>) -> bool {
    old_pid != new_pid || old_process != new_process
}
/// Whether a tracked engine is gone or replaced, rather than one poll having failed.
fn engine_disappeared(up: bool, tracked: Option<u32>, tracked_process: Option<&str>, listener: Option<u32>, listener_process: Option<&str>) -> bool {
    let replaced = match (tracked, listener) {
        (Some(old), Some(new)) => process_changed(old, tracked_process, new, listener_process),
        _ => false,
    };
    (up || tracked.is_some()) && listener.is_none() || replaced
}
pub fn gone(s: &mut Seen) { (s.up, s.ready, s.doing, s.active, s.queued, s.raw, s.chat) = (false, false, "idle", 0, 0, None, 0); s.agents.clear(); s.marks.clear(); s.knows.clear(); s.prompt = None; (s.pid, s.same, s.from, s.prompts, s.lan, s.lan_control) = (None, false, None, (0.0, 0.0), false, false); }

/// GiB of graphics memory in use and in all.
fn vram(ui: &Ui) -> Option<(f64, f64)> {
    let c = ui.card.as_ref().filter(|c| c.memory > 0)?;
    Some((crate::win::of_card(&crate::win::vram_in_use(), c.luid, &c.id)?, c.memory as f64 / GIB))
}

/// Whether somebody has the page open. A browser asks for a page in the background only once a minute.
pub fn open(ui: &Ui) -> bool { ui.asked.lock().unwrap().is_some_and(|t| t.elapsed() < Duration::from_secs(90)) }

/// Everything the status page shows. Unknown things are null: the page leaves them out.
pub fn state(ui: &Ui) -> String {
    *ui.asked.lock().unwrap() = Some(Instant::now());
    let own = ui.own.lock().unwrap().clone();
    let (last_id, last_name) = ui.kept.lock().unwrap().last.clone();
    // api_key() also looks at the engine state. Take that snapshot before
    // locking `seen`, or this thread would try to lock the same mutex twice.
    let (served, login) = (ui.served(), ui.served() && ui.api_key().is_some());
    let mut s = ui.seen.lock().unwrap();
    let ours = matches!(own.phase, Phase::Loading | Phase::Ready);
    let engine = match own.phase { Phase::Loading => "loading", Phase::Ready => "ready", _ if s.up => if s.ready { "ready" } else { "loading" }, Phase::Crashed => "crashed", Phase::None => "none" };
    let crashed = engine == "crashed";
    let name = if ours || crashed { own.what.name.clone() } else if s.up { s.name.clone() } else { last_name };
    let id = if ours || crashed { own.what.id.clone() } else if s.up { String::new() } else { last_id };
    if !s.up { s.become_(ui, &name); } // so that its last speeds are there before and after it runs
    let some = |x: usize| if x > 0 { x.to_string() } else { "null".into() };
    let live = engine == "ready" && s.up;
    let doing = if live { s.doing } else { "idle" };
    let agents: Vec<String> = s.agents.iter().map(|a| format!("{{\"slot\":{},\"state\":{},\"prompt\":{},\"read\":{},\"written\":{},\"speed\":{:.1}}}", a.slot, q(&a.state), a.prompt, a.read, a.written, a.speed)).collect();
    let lines = |l: Vec<String>| l.iter().map(|x| q(x)).collect::<Vec<_>>().join(",");
    let secs = |t: Option<Instant>| t.map_or("null".into(), |t| format!("{:.1}", t.elapsed().as_secs_f64()));
    let stage = s.log.stage.unwrap_or("Starting");
    // with `serve --ui` it is about our own address, whatever the engine does
    let (port, lan, control, way) = match ui.front() { Some(f) => (f.ports[0], f.open.load(SeqCst), f.lan.is_some(), f.lan.as_ref().map_or(Default::default(), |l| l.lock().unwrap().way)), None => (ui.engine[0], live && s.lan, live && s.lan_control, s.way) };
    let way = way.json(port);
    let mut o = format!("{{\"ui\":\"pyroclast\",\"files\":\"{:x}\",\"version\":{},\"port\":{port},\"served\":{},\"login\":{},\"lan\":{lan},\"lan_control\":{control},{way},\"engine\":\"{engine}\",\"own\":{},\"id\":{},\"name\":{},", super::files(), q(crate::VERSION), served, login, ours || s.theirs().is_some(), q(&id), q(&name));
    o += &format!("\"since\":{},\"stage\":{},\"why\":{},\"note\":{},\"log\":[{}],", if ours { secs(Some(own.since)) } else { "null".into() }, if engine == "loading" { q(stage) } else { "null".into() },
        q(if crashed { &own.why } else { "" }), q(if ours || crashed { &own.note } else { "" }), if crashed { lines(keeper::last_words(&ui.root)) } else { String::new() });
    o += &format!("\"engine_version\":{},\"pictures\":{},\"ctx\":{},\"fit\":{},\"experts\":{},", q(if live { &s.version } else { "" }), live && s.sees, if live { some(s.ctx) } else { "null".into() }, s.fit, s.experts);
    o += &format!("\"doing\":\"{doing}\",\"busy\":{},\"speed\":{:.1},\"tokens\":{},\"active\":{},\"queued\":{},\"slots\":{},\"agents\":[{}],\"prompt\":{},\"chat\":{},", if doing == "idle" { "null".into() } else { secs(s.began) }, if doing == "writing" { steady(&s.marks).unwrap_or(0.0) } else { 0.0 }, (s.total - s.first).max(0.0), s.active, s.queued, s.slots.max(1), if live { agents.join(",") } else { String::new() }, s.prompt.filter(|_| live).map_or("null".into(), |p| format!("[{},{},{},{:.2}]", p[0], p[1], p[2], p[3] / 1000.0)), if live { some(s.chat) } else { "null".into() });
    o += &format!("\"learnt\":{},", s.learnt.as_ref().filter(|_| live).map_or("null".into(), Learnt::json));
    let numbers = |t: Option<&[f64]>| t.filter(|_| live).map_or("null".into(), |t| format!("[{}]", t.iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>().join(",")));
    o += &format!("\"storage\":{},\"token_time\":{},", numbers(s.storage.as_ref().map(|t| &t[..])), numbers(s.token_time.as_ref().map(|t| &t[..])));
    o += &format!("\"last\":{},\"ram\":{},", s.last.json(), s.pc.ram.map_or("null".into(), |r| format!("[{},{}]", r.1.saturating_sub(r.0), r.1)));
    // ---- the card, the processor, what the model does with them
    let n = &s.pc.now;
    let whole = |x: Option<u32>| x.map_or("null".into(), |x| x.to_string());
    let part = |x: Option<f64>| x.map_or("null".into(), |x| format!("{x:.3}"));
    o += &format!("\"pc\":{{\"load\":{},\"memory\":{},\"most\":{},\"clock\":{},\"power\":{},\"hot\":{},\"cpu\":{},\"own_cpu\":{},\"files\":{}}},", whole(n.load), whole(n.memory), whole(n.most), whole(n.clock), whole(n.power), whole(n.hot), part(n.cpu), part(n.own_cpu), n.files.map_or("null".into(), |f| format!("[{:.4},{:.4}]", f[0], f[1])));
    let up = (live || engine == "loading") && s.up;
    let seconds = s.from.filter(|_| up).and_then(|t| t.elapsed().ok()).map(|t| t.as_secs_f64());
    let prompts = s.prompts.0 + s.prompts.1;
    o += &format!("\"up\":{},\"answers\":{},\"hit\":{},\"step\":{},\"kept\":{},", part(seconds), if live && s.mine { s.log.answers.to_string() } else { "null".into() }, part(s.log.hit.filter(|_| live)), part(s.log.step.filter(|_| live)), part((live && prompts > 0.0).then(|| s.prompts.1 / prompts)));
    // GiB of the model that stay on the card, of its experts and the chat, of other programs, and free
    o += &format!("\"vram\":{},", s.pc.vram.map_or("null".into(), |(used, all)| {
        let own = n.own.filter(|_| up).map_or(0.0, |o| o.0.max(0.0) / GIB).min(used);
        let model = s.log.weights.min(own);
        format!("{{\"all\":{all:.2},\"own\":{own:.2},\"model\":{model:.2},\"other\":{:.2},\"free\":{:.2}}}", used - own, (all - used).max(0.0))
    }));
    let one = |x: Option<f64>| x.map_or("null".into(), |v| format!("{v:.1}"));
    let past: Vec<String> = s.past.iter().map(|p| format!("[{:.2},{},{},{}]", since(p.at), p.reads, one(p.read), one(p.write))).collect();
    let f = s.facts();
    let two = |v: Option<(String, String)>| v.map_or("null".into(), |v| format!("[{},{}]", q(&v.0), q(&v.1)));
    // of the last answer while the model runs, else on average
    let limit = s.token_time.filter(|_| live).map(|t| [t[1], t[2], t[3], t[4]]).or(s.history.parts()).map(history::limit);
    o += &format!("\"history\":{},\"limit\":{},", s.history.page(), limit.map_or("null".into(), |l| format!("[{},{},{}]", l.0, q(l.1), q(&l.2))));
    o + &format!("\"clock\":{:.2},\"past\":[{}],\"alarm\":{},\"facts\":[{}]}}", since(Instant::now()), if live { past.join(",") } else { String::new() }, two(insight::alarm(&f).filter(|_| up)), if live { lines(insight::facts(&f)) } else { String::new() })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn a_lost_adopted_engine_is_not_a_transient_poll() {
        assert!(engine_disappeared(false, Some(42), None, None, None));
        assert!(engine_disappeared(true, Some(42), None, None, None));
        assert!(engine_disappeared(false, Some(42), None, Some(43), None));
        assert!(!engine_disappeared(true, Some(42), None, Some(42), None));
        assert!(!engine_disappeared(false, None, None, None, None));
        assert!(engine_disappeared(false, Some(42), Some("old"), Some(42), Some("new")));
        assert!(!engine_disappeared(false, Some(42), Some("same"), Some(42), Some("same")));
    }
    #[test] fn only_a_real_fire_is_shown() {
        let of = |t: &str| Learnt::of(&J::parse(t).unwrap());
        let l = of(r#"{"tokens":300,"experts":8,"there":[0.94,0.87],"fire":[[1,2,3,8],[0,0,0,0]]}"#).unwrap();
        assert_eq!((l.tokens, l.experts, l.there, l.fire.len()), (300.0, 8, Some([0.94, 0.87]), 2));
        assert_eq!(of(&l.json()), Some(l));
        for bad in [r#"{"tokens":3,"experts":8,"fire":[[1,2,3]]}"#, r#"{"tokens":3,"experts":8,"fire":[[1,2,3,9]]}"#, r#"{"tokens":3,"experts":0,"fire":[[0,0,0,0]]}"#, r#"{"tokens":3,"experts":8,"fire":[]}"#, r#"{"experts":8,"fire":[[1,2,3,8]]}"#] { assert_eq!(of(bad), None, "{bad}"); }
        assert!(Learnt::of(&J::parse("null").unwrap()).is_none());
    }
    #[test] fn a_long_prompt_shows_its_speed_while_it_is_read() {
        let mut s = Seen::default();
        // `prompt`: known, all, known from before, milliseconds; `read`: tokens and milliseconds of all that were read
        let look = |s: &mut Seen, prompt: &str, read: (u32, u32)| {
            s.stats(&J::parse(&format!(r#"{{"active":{},"decoding":0,"slots":1,"queued":0,"agents":[],"prompt":{prompt},"tokens_total":0,"read":[{},{}],"last":null,"now":1.0}}"#, (prompt != "null") as u32, read.0, read.1)).unwrap());
            s.remember();
        };
        let near = |p: &Past, v: f64| p.read.is_some_and(|r| (r - v).abs() < 1.0);
        look(&mut s, "null", (5000, 2000));
        // 2,000 tokens per second, after 1,000 that were there
        for i in 0..8 {
            look(&mut s, &format!("[{},90000,1000,{}]", 1000 + i * 800, i * 400), (5000, 2000));
            // the first second has no speed of its own, then it gets the one that was measured over it
            assert!(s.past.iter().skip(1).all(|p| p.reads && if i < 4 { p.read.is_none() } else { near(p, 2000.0) }), "{i}");
        }
        // no news between two looks: the speed stays
        look(&mut s, "[6600,90000,1000,2800]", (5000, 2000));
        assert!(near(s.past.back().unwrap(), 2000.0));
        // it gets slower, and what was shown before stays as it was
        for i in 1..6 { look(&mut s, &format!("[{},90000,1000,{}]", 6600 + i * 400, 2800 + i * 400), (5000, 2000)); }
        assert!(near(s.past.back().unwrap(), 1000.0) && near(&s.past[5], 2000.0));
        // its end is no peak of its own
        look(&mut s, "null", (94000, 60000));
        assert_eq!(s.past.back().unwrap().read, Some(0.0));
        // another one right after it begins anew, and a short one gets its speed at the end as ever
        look(&mut s, "[50000,90000,1000,40000]", (94000, 60000)); look(&mut s, "[60000,90000,1000,41000]", (94000, 60000));
        assert!(near(s.past.back().unwrap(), 10000.0));
        look(&mut s, "[2300,3000,2000,100]", (184000, 100000));
        assert_eq!(s.past.back().unwrap().read, None);
        look(&mut s, "null", (185000, 100500));
        assert!(near(&s.past[s.past.len() - 2], 2000.0) && s.past.back().unwrap().read == Some(0.0));
        // one between two looks is still seen
        look(&mut s, "null", (185300, 100600));
        assert!(near(s.past.back().unwrap(), 3000.0));
    }
    #[test] fn reads_what_the_server_says() {
        let mut s = Seen::default();
        s.health(&J::parse(r#"{"status":"loading","engine":"pyroclast","version":"1","model":"M","vision":false,"max_ctx":0}"#).unwrap());
        assert!(s.up && !s.ready);
        s.health(&J::parse(r#"{"status":"ok","version":"1","vision":true,"max_ctx":65536,"vram_experts":3,"total_experts":9}"#).unwrap());
        assert!(s.ready && s.sees && s.ctx == 65536 && s.experts == 9);
        let at = |now: f64, total: u32, decoding: u32, last: &str| J::parse(&format!(r#"{{"active":1,"decoding":{decoding},"slots":2,"queued":0,"agents":[{{"slot":1,"state":"writing","prompt":10,"read":10,"written":{total}}}],"tokens_total":{total},"last":{last},"now":{now}}}"#)).unwrap();
        assert!(!s.stats(&at(100.0, 0, 0, "null")));
        assert_eq!(s.doing, "reading");
        for i in 0..10 {
            s.stats(&at(101.0 + i as f64 * 0.4, i * 40, 1, "null")); s.remember();
            // the first second has no speed of its own, then it gets the one that was measured over it
            assert!(s.past.iter().all(|p| if i < 3 { p.write.is_none() } else { (p.write.unwrap() - 100.0).abs() < 1.0 }), "{i}");
        }
        assert!((pace(&s.marks) - 100.0).abs() < 1.0 && (s.agents[0].speed - 100.0).abs() < 1.0);
        // a prompt: its speed is known when it has been read, and then it holds for all of it
        let reads = |now: f64, active: u32, tokens: u32, ms: u32| J::parse(&format!(r#"{{"active":{active},"decoding":0,"slots":1,"queued":0,"agents":[],"tokens_total":360,"read":[{tokens},{ms}],"last":null,"now":{now}}}"#)).unwrap();
        s.past.clear();
        for i in 0..4 { s.stats(&reads(105.0 + i as f64 * 0.4, 1, 5000, 2000)); s.remember(); }
        assert!(s.past.len() == 4 && s.past.iter().all(|p| p.reads && p.read.is_none() && p.write == Some(0.0)));
        s.stats(&reads(106.6, 0, 9000, 4000)); s.remember();
        assert!(s.past.iter().take(4).all(|p| p.read == Some(2000.0)) && s.past[4].read == Some(0.0));
        // a short one between two looks, then a few tokens that say nothing
        s.stats(&reads(107.0, 0, 9300, 4100)); s.remember(); s.stats(&reads(107.4, 0, 9305, 4150)); s.remember();
        assert!(s.past[5].read == Some(3000.0) && s.past[6].read == Some(0.0));
        let last = r#"{"cache_n":100,"prompt_n":2000,"prompt_ms":500.0,"predicted_n":300,"predicted_per_second":150.5}"#;
        assert!(s.stats(&at(110.0, 400, 0, last)) && !s.stats(&at(110.4, 400, 0, last)));
        // how far it is, from engines that say it
        assert!(s.prompt.is_none());
        s.stats(&J::parse(r#"{"active":1,"decoding":0,"slots":1,"agents":[],"prompt":[72500,74000,2000,35000],"tokens_total":360,"read":[2000,500],"last":null,"now":110.4}"#).unwrap());
        assert_eq!(s.prompt, Some([72500.0, 74000.0, 2000.0, 35000.0]));
        // where the weights are and where the time went, from engines that say it
        assert!(s.storage.is_none() && s.token_time.is_none());
        s.stats(&J::parse(r#"{"active":0,"agents":[],"tokens_total":360,"last":null,"storage":[5,3,0],"token_time":[6.4,1.1,3.9,0,1.4],"now":110.5}"#).unwrap());
        assert_eq!((s.storage, s.token_time), (Some([5.0, 3.0, 0.0]), Some([6.4, 1.1, 3.9, 0.0, 1.4])));
        // two agents: between the portions of that prompt the other one wrote, so its time says nothing about the speed; one agent: it does
        assert_eq!(s.last, Speeds { read: Some((2000.0, 2100.0, 0.5)), write: Some((300.0, 150.5)), long: 0.0 });
        let two = |tokens: u32, ms: u32| J::parse(&format!(r#"{{"active":1,"decoding":1,"slots":2,"queued":0,"agents":[],"tokens_total":400,"read":[{tokens},{ms}],"last":null,"now":110.6}}"#)).unwrap();
        s.stats(&two(9305, 4150)); s.stats(&two(11305, 4550));
        assert_eq!(s.last.long, 5000.0);
        s.last.add(&J::parse(last).unwrap(), true);
        assert_eq!(s.last.long, 4000.0);
        s.raw = J::parse(last).ok();
        assert_eq!(s.chat, 2400);
        // the chat grows while it is answered, from engines that say it
        s.stats(&J::parse(r#"{"active":1,"decoding":1,"slots":1,"agents":[],"chat":2650,"tokens_total":400,"last":null,"now":110.8}"#).unwrap());
        assert_eq!(s.chat, 2650);
        // a short follow-up leaves the speeds alone
        assert!(!s.stats(&at(111.0, 405, 0, r#"{"cache_n":2400,"prompt_n":5,"prompt_ms":50,"predicted_n":5,"predicted_per_second":90}"#)));
        assert_eq!(Speeds::from(&J::parse(&s.last.json()).unwrap()), s.last);
        assert_eq!(Speeds::from(&J::parse(r#"{"read":null,"write":[42,269.2],"read_speed":0.0}"#).unwrap()), Speeds { read: None, write: Some((42.0, 269.2)), long: 0.0 });
    }
}
