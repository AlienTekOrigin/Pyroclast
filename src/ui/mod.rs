// `pyroclast ui`: a page in the browser to start and stop models, change their settings, check the PC and chat. This program only serves
// the page and looks after the engine, which runs as a process of its own (keeper.rs): it loads no model and never touches the card.
//
// The page can start programs and read file names, so nobody else may use it: it listens on 127.0.0.1 only, `allowed` refuses other
// web pages, and models are named by an id from our own scan, never by a path.
//
// `pyroclast serve --ui` (`front`) is the same page on the server's own address and port, on a network too if --bind says so. This program
// then answers for both: what belongs to the page itself, everything else through the engine, which is a process of its own here too and
// listens on a port that only this PC reaches. So address and page stay when a model is changed, stopped or ends with an error. With
// --api-key both ask for the key: the page once (login.rs), the API with every request.
mod chats;
mod connect;
mod fetch;
mod history;
mod hub;
mod insight;
mod jobs;
mod keeper;
mod login;
mod models;
mod pc;
pub use pc::room;
mod remove;
mod router;
mod sensors;
mod settings;
mod watch;
mod web;
pub use pc::lan_ips;

use crate::json::{q, J};
use crate::key::Key;
use crate::server::{self, at_home, gone, read_request, reason, Request};
use keeper::{Do, Own, Phase, Start};
use std::io::{BufReader, Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::sync::mpsc::{channel, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Where the engine listens if nothing else is said, as in `serve`.
const PORTS: [u16; 2] = [8083, 8082];
const PORT: u16 = 8090;
/// With `serve --ui`: from here on a free port is looked for, for the engine. Below those that systems give to outgoing connections.
const INNER: u16 = 18083;

/// Tells the files of the page apart from those of another version: a page that was left open over an update loads itself anew.
fn files() -> u64 {
    static MARK: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MARK.get_or_init(|| {
        use std::hash::{DefaultHasher, Hash, Hasher};
        let mut h = DefaultHasher::new();
        [include_str!("page/index.html"), include_str!("page/ui.css"), include_str!("page/ui.js"), include_str!("page/get.js"), include_str!("page/chat.js")].hash(&mut h);
        h.finish()
    })
}
/// What the page remembers: a folder with models that the user named, the mirror that models come from (empty: Hugging Face), and the model that ran last (id and name). In ui.json.
#[derive(Default, Clone, PartialEq)]
struct Kept { folder: String, mirror: String, last: (String, String), api_key: String }
/// The engine key and this page's authentication key, changed as one state.
#[derive(Clone, Default)]
struct ActiveKey {
    pid: Option<u32>,
    /// OS identity of the process, so a reused PID is a different engine.
    process: Option<String>,
    key: Option<String>,
    /// Whether `key` describes a real engine, including an explicitly empty key.
    known: bool,
    ui_auth: Option<String>,
}
/// The models that were found, and where was looked.
#[derive(Default)]
struct Scan { busy: bool, folders: Vec<PathBuf>, list: Vec<models::Found> }

/// Who may open the page. `Here`: only this PC, on this port. `Served`: whoever reaches the server (serve --ui).
enum Door { Here(u16), Served(Served) }
/// The page on the server's address: under an address, a name that the user trusts (--hosts) or the one from Tailscale. `lan`, `open`: as in the server
/// itself, whose own doors stay shut here, or there would be a way past this program. `login`: only with --api-key.
struct Served { hosts: Vec<String>, https: Option<String>, ports: Vec<u16>, open: AtomicBool, lan: Option<Mutex<server::Lan>>, login: login::Login }
impl Served {
    fn new(hosts: Vec<String>, https: Option<String>, ports: &[u16], open: bool, _key: bool) -> Served {
        Served { hosts, https, ports: ports.to_vec(), open: AtomicBool::new(open), lan: (!open).then(Mutex::default), login: login::Login::new(ports[0]) }
    }
}
/// What others can do on this address.
const CAN: &str = "use the model and read its answers, and on the page start, stop and delete models, download others and read the chats that are kept here";
/// What followed `serve --ui`: the options for the engine, and the id of the model they were meant for.
#[derive(Default)]
struct Typed { id: String, options: Vec<(String, String)> }

pub struct Ui {
    door: Door,
    /// Where we find the engine, on this PC.
    engine: Vec<u16>,
    /// Where other programs on this PC find it: host and port.
    api: String,
    typed: Typed,
    /// The folder of pyroclast.ps1 and pyroclast.sh, with settings.json and logs.
    root: PathBuf,
    /// --models
    extra: Option<PathBuf>,
    /// The folder of the model that followed `serve --ui`.
    beside: Option<PathBuf>,
    card: Option<pc::Card>,
    keeper: Mutex<Sender<Do>>,
    own: Mutex<Own>, // before `seen`, if both are needed
    seen: Mutex<watch::Seen>,
    scan: Mutex<Scan>,
    kept: Mutex<Kept>,
    /// A command-line or environment key overrides the key saved on the Setup page.
    api_key: Option<String>,
    /// Whether that override was supplied, including an explicitly empty key.
    api_key_override: bool,
    /// The engine key, its process, and this UI's authentication key together.
    /// A known key always has a PID; `key == None` means authentication is off.
    active: Mutex<ActiveKey>,
    /// Serializes compound saved/active key changes, including Setup saves.
    key_operation: Mutex<()>,
    asked: Mutex<Option<Instant>>,
    connections: AtomicUsize,
    hub: hub::Hub,
    jobs: jobs::Jobs,
    /// Taken before `scan`, if both are needed.
    link: Mutex<connect::Link>,
    /// --router
    router: Option<router::Router>,
}

pub fn run(a: &crate::Args) -> Result<(), String> {
    let port: u16 = a.num("port", PORT)?;
    let engine = match a.str("engine-port") { None => PORTS.to_vec(), Some(p) => p.split(',').map(|p| p.trim().parse().map_err(|_| format!("--engine-port: '{p}' is not a port"))).collect::<Result<_, _>>()? };
    let api_key_override = a.str("api-key").is_some() || std::env::var_os("PYROCLAST_API_KEY").is_some();
    let api_key = crate::api_key(a)?;
    let browser = match a.str("browser").unwrap_or("on") { "on" => true, "off" => false, x => return Err(format!("--browser {x}: it is on or off")) };
    // a script started an engine and wants it to be seen: no second page beside an open one, no window, and this program ends when it is not needed
    let aside = match a.str("aside").unwrap_or("off") { "on" => true, "off" => false, x => return Err(format!("--aside {x}: it is on or off")) };
    let extra = extra(a)?;
    let url = format!("http://127.0.0.1:{port}");
    let listen = match TcpListener::bind(("127.0.0.1", port)) {
        Ok(l) => l,
        // started a second time: show the page that is there
        Err(_) if there(port).is_some() => {
            let open = aside && there(port).is_some_and(|s| s.contains("\"open\":true"));
            println!("The page is there already: {url}");
            if browser && !open { pc::open(&url); }
            return Ok(());
        }
        Err(e) => return Err(format!("port {port}: {e}\nAnother program uses it. Choose another one with --port N")),
    };
    let api = format!("127.0.0.1:{}", engine[0]);
    let ui = begin(Door::Here(port), engine, api, Typed::default(), extra, None, api_key_override, api_key, false)?;
    if aside { let u = ui.clone(); go("aside", move || leave(&u))?; }
    println!("Pyroclast {}: {url}", crate::VERSION);
    if !aside { println!("This window belongs to the page. Closing it (or Ctrl+C) also stops the model that was started there."); }
    if browser && !pc::open(&url) { println!("No browser could be opened. Open the address above yourself."); }
    accept(&ui, listen);
    Ok(())
}

/// `pyroclast serve --ui`: the page and the engine's API on the same address and ports.
pub fn front(a: &crate::Args, ports: &[u16], hosts: Vec<String>, lan: bool, way: server::Way, key: Option<Key>) -> Result<(), String> {
    let ip = server::address(a.str("bind").unwrap_or("127.0.0.1"), CAN, key.is_some())?;
    let (extra, https) = (extra(a)?, crate::tailscale_host(a.str("tailscale"))?);
    let router = a.str("router") == Some("on");
    if router { alone(a)?; }
    // without --model it is the one that `serve` takes, if that is there; if not, one is chosen on the page
    let model = match crate::model_dir(a) {
        _ if router => None,
        Ok(m) if !m.exists() => return Err(format!("--model {}: there is no such file or folder", m.display())),
        Ok(m) => Some(m),
        Err(e) if a.str("model").is_some() => return Err(e),
        Err(_) => None,
    };
    let mut open = ports.iter().map(|&p| TcpListener::bind((ip, p)).map_err(|e| format!("port {p}: {e}"))).collect::<Result<Vec<_>, _>>()?;
    let inner = (INNER..INNER + 100).find(|p| !ports.contains(p) && TcpListener::bind((Ipv4Addr::LOCALHOST, *p)).is_ok()).ok_or("no free port was found for the engine")?;
    let mut options: Vec<(String, String)> = a.opt.iter().filter(|o| !["ui", "router", "port", "bind", "lan", "lan-bind", "lan-port", "api-key", "models", "model"].contains(&o.0.as_str())).map(|(k, v)| (k.clone(), v.clone())).collect();
    options.sort();
    let (mut typed, mut first, mut beside) = (Typed { id: String::new(), options }, None, None);
    if let Some(m) = model {
        let name = crate::served_name(a)?;
        let (file, key) = models::named(&m, &name);
        typed.id = models::id(&file);
        beside = file.parent().map(PathBuf::from);
        first = Some(Start { id: typed.id.clone(), name, model: a.str("model").unwrap_or(&key).into(), key, typed: true, undo: None, again: false });
    }
    // 0.0.0.0 is every address of this PC, and no address to go to
    let api = SocketAddr::new(if ip.is_unspecified() { IpAddr::V4(Ipv4Addr::LOCALHOST) } else { ip }, ports[0]).to_string();
    let mut served = Served::new(hosts, https, ports, !ip.is_loopback(), key.is_some());
    if let Some(l) = &mut served.lan { l.get_mut().unwrap().way = way; }
    let door = Door::Served(served);
    let api_key_override = a.str("api-key").is_some() || std::env::var_os("PYROCLAST_API_KEY").is_some();
    let api_key = key.as_ref().map(|k| k.text().to_owned());
    let ui = begin(door, vec![inner], api, typed, extra, beside, api_key_override, api_key, router)?;
    println!("Pyroclast {}: the page http://{}, for other programs http://{1}/v1{}", crate::VERSION, ui.api, if ui.api_key().is_some() { ", both with your key" } else { "" });
    match first { Some(s) => ui.tell(|t| Do::Start(Box::new(s), t))?, None if router => println!("Every request names its model, which is loaded when it is needed: http://{}/v1/models lists them.", ui.api), None => println!("No model was named with --model: choose one on the page.") }
    if lan { if let Err(why) = switch_lan(&ui, Some(way)) { eprintln!("  no LAN access: {why}"); } }
    let main = open.remove(0);
    for l in open { let u = ui.clone(); go("http accept", move || accept(&u, l))?; }
    accept(&ui, main);
    Ok(())
}

/// With --router no model is named, and what counts for one model alone comes from its settings.
fn alone(a: &crate::Args) -> Result<(), String> {
    if a.str("model").is_some() { return Err("--router and --model do not go together: with --router every request names its model".into()); }
    let known = |k: &str| ["ui", "router", "port", "bind", "lan", "lan-bind", "lan-port", "api-key", "models"].contains(&k) || keeper::FOR_ALL.contains(&k);
    let mut other: Vec<&String> = a.opt.keys().filter(|k| !known(k)).collect();
    other.sort();
    other.first().map_or(Ok(()), |k| Err(format!("--{k} is about one model: with --router choose it on the Settings page, for each model")))
}
/// --models
fn extra(a: &crate::Args) -> Result<Option<PathBuf>, String> { a.str("models").map(|d| std::path::absolute(d).ok().filter(|d| d.is_dir()).ok_or_else(|| format!("--models {d}: there is no such folder"))).transpose() }
fn go(name: &str, f: impl FnOnce() + Send + 'static) -> Result<(), String> { std::thread::Builder::new().name(name.into()).spawn(f).map(|_| ()).map_err(|e| e.to_string()) }

/// PYROCLAST_DATA: the folder for what belongs to the page (settings, chats, logs, downloads) and for saved chats, if that cannot lie beside the
/// program: in a container it would be gone with it.
pub fn data() -> Option<PathBuf> { std::env::var_os("PYROCLAST_DATA").filter(|d| !d.is_empty()).map(PathBuf::from) }
/// Everything behind the page: who looks after the engine, who watches it, the downloads and the first look for models.
fn begin(door: Door, engine: Vec<u16>, api: String, typed: Typed, extra: Option<PathBuf>, beside: Option<PathBuf>, api_key_override: bool, api_key: Option<String>, router: bool) -> Result<Arc<Ui>, String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let root = match data() {
        Some(d) => { std::fs::create_dir_all(&d).map_err(|e| format!("PYROCLAST_DATA={}: {e}", d.display()))?; d }
        None => exe.ancestors().find(|d| d.join("pyroclast.ps1").is_file() || d.join("pyroclast.sh").is_file()).or(exe.parent()).unwrap_or(&exe).to_path_buf(),
    };
    let (kept, link) = (Kept::load(&root), connect::Link::load(&root));
    let active_api_key = if api_key_override { api_key.clone() } else { (!kept.api_key.is_empty()).then(|| kept.api_key.clone()) };
    let ui_auth_key = active_api_key.clone();
    hub::use_mirror(mirror(&kept)?);
    let (tx, rx) = channel();
    let ui = Arc::new(Ui { door, engine, api, typed, root, extra, beside, card: pc::card(), keeper: Mutex::new(tx), own: Mutex::default(), seen: Mutex::default(), scan: Mutex::default(), kept: Mutex::new(kept), api_key, api_key_override, active: Mutex::new(ActiveKey { pid: None, process: None, key: active_api_key, known: false, ui_auth: ui_auth_key }), key_operation: Mutex::default(), asked: Mutex::default(), connections: AtomicUsize::new(0), hub: Default::default(), jobs: Default::default(), link: Mutex::new(link), router: router.then(Default::default) });
    // A script may have started the engine before this page. Adopt its key
    // before the first request, rather than leaving the UI open until the watcher wakes.
    if let Some(pid) = sensors::listener(ui.engine[0]) {
        ui.adopt_api_key(pid, false);
    }
    ui.jobs.load(&ui.root);
    let u = ui.clone(); go("keeper", move || keeper::run(&u, rx))?;
    let u = ui.clone(); go("watch", move || watch::run(&u))?;
    let u = ui.clone(); go("downloads", move || jobs::Jobs::run(&u))?;
    rescan(&ui);
    Ok(ui)
}

/// Serves whoever comes, for as long as the program runs.
fn accept(ui: &Arc<Ui>, listen: TcpListener) {
    for s in listen.incoming() {
        let Ok(s) = s else { std::thread::sleep(Duration::from_millis(50)); continue };
        meet(ui, s);
    }
}
fn meet(ui: &Arc<Ui>, s: TcpStream) {
    if ui.connections.load(SeqCst) >= 64 { return; } // dropping it closes it
    ui.connections.fetch_add(1, SeqCst);
    let u = ui.clone();
    if go("http", move || { let _ = serve(s, &u); u.connections.fetch_sub(1, SeqCst); }).is_err() { ui.connections.fetch_sub(1, SeqCst); }
}
/// Opens the page and the API to this PC's network, or closes them again: --lan, and the switch on the page.
fn switch_lan(ui: &Arc<Ui>, way: Option<server::Way>) -> Result<(), String> {
    let (Some(f), u) = (ui.front(), ui.clone()) else { return Err("this is not the server".into()) };
    server::switch_ports(&f.lan, &f.open, &f.ports, way, lan_ips, &server::others(CAN, ui.api_key().is_some()), move |s| meet(&u, s))
}

/// What our page on a port says, also one from before it knew /api/open.
fn there(port: u16) -> Option<String> { ["/api/open", "/api/state"].iter().find_map(|p| watch::ask(port, p).filter(|s| s.starts_with("{\"ui\":\"pyroclast\""))) }

/// Ends this program when nobody has had the page open for ten minutes, no engine runs and nothing is being downloaded.
fn leave(ui: &Ui) {
    let mut last = Instant::now();
    loop {
        std::thread::sleep(Duration::from_secs(5));
        let needed = watch::open(ui) || ui.jobs.busy() || matches!(ui.own.lock().unwrap().phase, Phase::Loading | Phase::Ready) || ui.seen.lock().unwrap().up;
        if needed { last = Instant::now(); } else if last.elapsed() > Duration::from_secs(600) { std::process::exit(0); }
    }
}

/// Where models come from: the mirror that was named on the page, else the one in PYROCLAST_HUB, else Hugging Face. Never another one than was asked for.
fn mirror(k: &Kept) -> Result<String, String> {
    let (from, said) = if k.mirror.is_empty() { ("PYROCLAST_HUB", std::env::var("PYROCLAST_HUB").unwrap_or_default()) } else { ("\"mirror\" in ui.json", k.mirror.clone()) };
    hub::mirror(&said).map_err(|e| format!("{from}: {e}"))
}
impl Kept {
    fn load(root: &std::path::Path) -> Kept {
        let j = std::fs::read_to_string(root.join("ui.json")).ok().and_then(|t| J::parse(&t).ok()).unwrap_or(J::Null);
        let s = |k: &str| j.get(k).and_then(J::str).unwrap_or("").to_string();
        Kept { folder: s("folder"), mirror: s("mirror"), last: (s("last_id"), s("last_name")), api_key: s("api_key") }
    }
    fn json(&self) -> String { format!("{{\n  \"folder\": {},\n  \"mirror\": {},\n  \"last_id\": {},\n  \"last_name\": {},\n  \"api_key\": {}\n}}", q(&self.folder), q(&self.mirror), q(&self.last.0), q(&self.last.1), q(&self.api_key)) }
}
impl Ui {
    fn front(&self) -> Option<&Served> { match &self.door { Door::Served(f) => Some(f), Door::Here(_) => None } }
    fn served(&self) -> bool { self.front().is_some() }
    /// The line by which the engine knows us. Read it for every request so a
    /// live key change also changes the next request from this page.
    fn pass(&self) -> String { self.api_key().map(|k| format!("Authorization: Bearer {k}\r\n")).unwrap_or_default() }
    fn remember(&self, change: impl FnOnce(&mut Kept)) {
        let mut k = self.kept.lock().unwrap();
        let before = k.clone();
        change(&mut k);
        if *k != before { let _ = settings::replace(&self.root.join("ui.json"), &k.json()); }
    }
    fn configured_api_key(&self) -> Option<String> {
        if self.api_key_override { return self.api_key.clone(); }
        let key = self.kept.lock().unwrap().api_key.clone();
        (!key.is_empty()).then_some(key)
    }
    fn engine_running(&self) -> bool {
        let own = self.own.lock().unwrap();
        let seen = self.seen.lock().unwrap();
        matches!(own.phase, Phase::Loading | Phase::Ready) || seen.up
    }
    fn engine_present(&self) -> bool {
        let (pid, _, known) = self.active_key_snapshot();
        self.engine_running() || known && pid.is_some() || sensors::listener(self.engine[0]).is_some()
    }
    /// One consistent view of the active process, key, and whether it is known.
    fn active_key_snapshot(&self) -> (Option<u32>, Option<String>, bool) {
        let active = self.active.lock().unwrap();
        (active.pid, active.key.clone(), active.known)
    }
    /// One consistent view of the process identity and whether it is known.
    fn active_process_snapshot(&self) -> (Option<u32>, Option<String>, bool) {
        let active = self.active.lock().unwrap();
        (active.pid, active.process.clone(), active.known)
    }
    fn active_api_key(&self) -> Option<String> { self.active.lock().unwrap().key.clone() }
    /// The process currently serving the engine port, if it can be identified.
    fn current_engine_pid(&self) -> Option<u32> {
        let own = self.own.lock().unwrap();
        if matches!(own.phase, Phase::Loading | Phase::Ready) { return Some(own.pid); }
        drop(own);
        if let Some(pid) = sensors::listener(self.engine[0]) { return Some(pid); }
        let seen = self.seen.lock().unwrap();
        if seen.up { if let Some(pid) = seen.process_id() { return Some(pid); } }
        None
    }
    fn api_key(&self) -> Option<String> {
        // A running engine keeps its key even if this page was launched with
        // an environment override; the override governs the next start instead.
        let running = self.engine_running();
        let (pid, key, known) = self.active_key_snapshot();
        if running || known && pid.is_some() { key } else { self.configured_api_key() }
    }
    fn ui_auth_key(&self) -> Option<String> { self.active.lock().unwrap().ui_auth.clone() }
    fn set_active_api_key(&self, pid: u32, key: Option<String>) {
        let _operation = self.key_operation.lock().unwrap();
        self.set_active_api_key_inner(pid, key);
    }
    fn set_active_api_key_inner(&self, pid: u32, key: Option<String>) {
        let mut active = self.active.lock().unwrap();
        active.pid = Some(pid);
        active.process = sensors::process_start(pid);
        active.key = key.clone();
        active.known = true;
        active.ui_auth = key;
    }
    /// Change an owned engine to the configured key. Reading the saved value
    /// and changing the active state are serialized with Setup saves.
    fn set_configured_api_key(&self, pid: u32) {
        let _operation = self.key_operation.lock().unwrap();
        let key = self.configured_api_key();
        self.set_active_api_key_inner(pid, key);
    }
    /// Read and adopt a foreign process's key without a Setup rotation between
    /// the read and the write. The fallback covers a launcher that has not yet
    /// written its record; `fallback` is false when already installed.
    fn adopt_api_key(&self, pid: u32, fallback: bool) -> bool {
        let _operation = self.key_operation.lock().unwrap();
        if fallback {
            let key = self.configured_api_key();
            self.set_active_api_key_inner(pid, key);
        }
        let key = self.launched_api_key(pid).or_else(|| sensors::api_key(pid));
        if let Some(key) = key {
            self.set_active_api_key_inner(pid, key);
            true
        } else {
            false
        }
    }
    #[cfg(test)]
    fn set_ui_api_key(&self, key: Option<String>) {
        let _operation = self.key_operation.lock().unwrap();
        self.set_ui_api_key_inner(key);
    }
    fn set_ui_api_key_inner(&self, key: Option<String>) { self.active.lock().unwrap().ui_auth = key; }
    fn clear_active_api_key(&self) {
        let _operation = self.key_operation.lock().unwrap();
        self.clear_active_api_key_inner();
    }
    fn clear_active_api_key_inner(&self) {
        let configured = self.configured_api_key();
        let mut active = self.active.lock().unwrap();
        active.pid = None;
        active.process = None;
        active.key = None;
        active.known = false;
        active.ui_auth = configured;
    }
    fn note_number(note: &J, key: &str) -> Option<u64> {
        match note.get(key) { Some(J::Num(n)) | Some(J::Str(n)) => n.parse().ok(), _ => None }
    }
    fn process_start(pid: u32) -> Option<String> { sensors::process_start(pid) }
    /// Read a key note only when it belongs to this exact process. The key is
    /// accompanied by a rotation generation and an OS process identity.
    fn key_note(path: &std::path::Path, pid: u32) -> Option<(Option<String>, u64)> {
        let text = std::fs::read_to_string(path).ok()?;
        let note = J::parse(text.trim_start_matches('\u{feff}')).ok()?;
        if note.get("pid").and_then(J::num).map(|n| n as u32) != Some(pid) { return None; }
        let Some(recorded) = note.get("process_started").and_then(J::str) else { return None; };
        if Self::process_start(pid).as_deref() != Some(recorded) { return None; }
        let key = note.get("api_key")?.str()?;
        let generation = Self::note_number(&note, "key_generation").unwrap_or(0);
        Some(((!key.is_empty()).then(|| key.to_string()), generation))
    }
    /// The newest key record for this exact engine process. A launcher note
    /// written after a live rotation has no generation, so the rotation wins.
    fn launched_api_key(&self, pid: u32) -> Option<Option<String>> {
        let start = Self::key_note(&self.root.join("logs/start.json"), pid);
        let active = Self::key_note(&self.root.join("logs/active-key.json"), pid);
        let (key, _) = match (start, active) {
            (Some(start), Some(active)) if active.1 > start.1 => active,
            (Some(start), Some(_)) => start,
            (Some(start), None) => start,
            (None, Some(active)) => active,
            (None, None) => return None,
        };
        Some(key)
    }
    fn write_key_note(path: &std::path::Path, note: &J) {
        let permissions = std::fs::metadata(path).ok().map(|m| m.permissions());
        if settings::replace(path, &note.python()).is_err() { return; }
        if let Some(permissions) = permissions { let _ = std::fs::set_permissions(path, permissions); }
        else {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
            }
        }
    }
    /// Keep the launcher's record of this process in step with a live key change.
    /// Always write the per-process record too: an external launcher can write
    /// start.json after this rotation, but cannot erase this newer generation.
    fn record_api_key(&self, pid: u32, key: Option<&str>) {
        let active_path = self.root.join("logs/active-key.json");
        let previous = Self::key_note(&active_path, pid).map(|n| n.1).unwrap_or(0);
        let now = std::time::SystemTime::now().duration_since(std::time::SystemTime::UNIX_EPOCH)
            .ok().and_then(|d| u64::try_from(d.as_nanos()).ok()).unwrap_or(0);
        let generation = now.max(previous.saturating_add(1));
        let started = Self::process_start(pid);
        let mut fields = vec![
            ("pid".into(), J::Num(pid.to_string())),
            ("api_key".into(), J::Str(key.unwrap_or("").to_string())),
            ("key_generation".into(), J::Num(generation.to_string())),
        ];
        if let Some(started) = &started { fields.push(("process_started".into(), J::Str(started.clone()))); }
        if std::fs::create_dir_all(active_path.parent().unwrap()).is_ok() { Self::write_key_note(&active_path, &J::Obj(fields)); }

        let path = self.root.join("logs/start.json");
        let existing = std::fs::read_to_string(&path).ok().and_then(|text| J::parse(text.trim_start_matches('\u{feff}')).ok());
        let Some(mut note) = existing else { return };
        if note.get("pid").and_then(J::num).map(|n| n as u32) != Some(pid) { return; } // another process's note
        let J::Obj(fields) = &mut note else { return };
        let value = J::Str(key.unwrap_or("").to_string());
        if let Some((_, old)) = fields.iter_mut().rev().find(|(k, _)| k == "api_key") { *old = value; }
        else { fields.push(("api_key".into(), value)); }
        let value = J::Num(generation.to_string());
        if let Some((_, old)) = fields.iter_mut().rev().find(|(k, _)| k == "key_generation") { *old = value; }
        else { fields.push(("key_generation".into(), value)); }
        if let Some(started) = &started {
            let value = J::Str(started.clone());
            if let Some((_, old)) = fields.iter_mut().rev().find(|(k, _)| k == "process_started") { *old = value; }
            else { fields.push(("process_started".into(), value)); }
        }
        Self::write_key_note(&path, &note);
    }
    fn folders(&self) -> Vec<PathBuf> {
        let picked = self.kept.lock().unwrap().folder.clone();
        let mut all = models::usual();
        for f in self.extra.iter().chain(&self.beside).cloned().chain((!picked.is_empty()).then(|| picked.into())) { if !all.contains(&f) { all.push(f); } }
        all
    }
    /// Where downloads go: the folder the user named, else the first of the usual ones, else a new one: beside Pyroclast's folder, as in the
    /// docs, or in it if it holds nothing but the program.
    fn store(&self) -> PathBuf {
        let picked = PathBuf::from(self.kept.lock().unwrap().folder.clone());
        if picked.is_dir() { return picked; }
        if let Some(f) = self.extra.iter().cloned().chain(models::usual()).chain(self.beside.clone()).next() { return f; }
        let beside = if self.root.join("pyroclast.ps1").is_file() || self.root.join("pyroclast.sh").is_file() { self.root.parent() } else { None };
        beside.unwrap_or(&self.root).join("models")
    }
    /// The card's memory and the PC's in GiB, 0 if not known.
    fn sizes(&self) -> (f64, f64) {
        let gib = (1u64 << 30) as f64;
        (self.card.as_ref().map_or(0.0, |c| (c.memory as f64 / gib).round()), pc::total_ram().map_or(0.0, |r| r as f64 / gib))
    }
    fn limits(&self) -> settings::Limits {
        let gib = (1u64 << 30) as f64;
        settings::Limits { cores: match crate::cpu::cores().len() { 0 => 16, n => n }, card: self.card.as_ref().filter(|c| c.memory > 0).map_or(999.0, |c| (c.memory as f64 / gib).round()), ram: pc::total_ram().map_or(999.0, |r| r as f64 / gib) }
    }
    /// Only what the scan found has an id, so nothing else can be started.
    fn found(&self, body: &J) -> Result<models::Found, String> {
        let id = body.get("id").and_then(J::str).unwrap_or("");
        self.scan.lock().unwrap().list.iter().find(|f| f.id == id).cloned().ok_or_else(|| "This model is no longer there. Look for models again.".into())
    }
    /// Whether this model is loaded or being loaded, by this program or by a script.
    fn runs(&self, f: &models::Found) -> bool {
        let mine = { let o = self.own.lock().unwrap(); matches!(o.phase, Phase::Loading | Phase::Ready) && o.what.id == f.id };
        mine || { let s = self.seen.lock().unwrap(); s.theirs().is_some() && s.name == f.name }
    }
    fn look(&self, f: &models::Found) -> remove::Look { let s = self.scan.lock().unwrap(); remove::look(f, &s.list, &s.folders) }
    /// Deletes the files that the page has shown, after ending the engine if it uses them.
    fn delete(&self, b: &J) -> Result<(), String> {
        if self.scan.lock().unwrap().busy { return Err("Pyroclast is still looking for models. Try again in a moment.".into()); }
        let f = self.found(b)?;
        let l = self.look(&f);
        if b.get("ticket").and_then(J::str) != Some(&l.ticket) { return Err("Its files have changed meanwhile, so nothing was deleted. Look at the list again.".into()); }
        if self.jobs.uses(&l.files) { return Err("A part of it is still being downloaded. Pause that download and delete it there.".into()); }
        if self.runs(&f) { self.stop()?; }
        else if { let s = self.seen.lock().unwrap(); s.up && s.name == f.name } && self.own.lock().unwrap().phase == Phase::None { return Err("It is running, started in another way. Stop it there first.".into()); }
        let folders = self.scan.lock().unwrap().folders.clone();
        let r = l.delete(&folders);
        if r.is_ok() { self.jobs.deleted(&l.files); self.scan.lock().unwrap().list.retain(|x| x.id != f.id); }
        r
    }
    fn tell(&self, what: impl FnOnce(Sender<Result<(), String>>) -> Do) -> Result<(), String> {
        let (tx, rx) = channel();
        let dead = |_| "The engine's keeper has ended. Start this program again.".to_string();
        self.keeper.lock().unwrap().send(what(tx)).map_err(|_| dead(()))?;
        rx.recv().map_err(|_| dead(()))?
    }
    fn stop(&self) -> Result<(), String> {
        if let Some(r) = &self.router { r.stopped(); }
        self.tell(Do::Stop)
    }
    fn start(&self, f: &models::Found, undo: Option<settings::Chosen>) -> Result<(), String> {
        if !f.verdict.ok { return Err(f.verdict.why.clone()); }
        let s = Start { id: f.id.clone(), name: f.name.clone(), model: f.model(), key: f.key().into(), typed: false, undo, again: false };
        self.tell(|t| Do::Start(Box::new(s), t))
    }
}

/// Looks for models in the background. A second one while the first is busy does nothing.
fn rescan(ui: &Arc<Ui>) {
    { let mut s = ui.scan.lock().unwrap(); if s.busy { return; } s.busy = true; }
    let u = ui.clone();
    let work = move || loop {
        let folders = u.folders();
        let mut list = models::scan(&folders);
        // the model that followed `serve --ui`, with a word table that lies elsewhere
        if let Some((f, table)) = list.iter_mut().find(|f| f.id == u.typed.id && !f.verdict.ok).zip(u.typed.options.iter().find(|o| o.0 == "ple")) { f.with_table(&table.1); }
        let again = u.folders() != folders; // another folder was named meanwhile
        let mut s = u.scan.lock().unwrap();
        (s.list, s.folders) = (list, folders);
        if !again { s.busy = false; drop(s); connect::sync(&u); return; }
    };
    if std::thread::Builder::new().name("scan".into()).spawn(work).is_err() { ui.scan.lock().unwrap().busy = false; }
}

fn ui_api_allowed(ui: &Ui, q: &Request) -> bool {
    let public = matches!(q.path.as_str(), "/api/open" | "/api/closed");
    !q.path.starts_with("/api/") || public || crate::server::authorized(q, ui.ui_auth_key().as_deref())
}

// ---------------------------------------------------------------- the page and its questions
/// Only this page may ask. A web page elsewhere sends its own Origin with every request that changes something; a name that was pointed at
/// 127.0.0.1 (DNS rebinding) shows in Host. So Host must be this server's address, Origin the same if there is one, and without one
/// nothing can be changed.
fn allowed(q: &Request, port: u16) -> Result<(), &'static str> {
    let host = q.host.to_ascii_lowercase();
    if host != format!("127.0.0.1:{port}") && host != format!("localhost:{port}") { return Err("this address does not belong to Pyroclast's page"); }
    match &q.origin {
        Some(o) if o.to_ascii_lowercase() == format!("http://{host}") => Ok(()),
        None if q.method == "GET" => Ok(()),
        _ => Err("only Pyroclast's own page may do this"),
    }
}

impl Door {
    fn allowed(&self, q: &Request) -> Result<(), String> {
        match self {
            Door::Here(port) => allowed(q, *port).map_err(String::from),
            Door::Served(f) => invited(q, &f.hosts, f.https.as_deref()),
        }
    }
}
/// The same on the server's address. There the page has as many addresses as the PC has, so Host may be any plain address: none can be pointed at
/// another PC. Names have to be known, as for the engine. Origin must be exactly that host, so a page from elsewhere can change nothing.
fn invited(q: &Request, hosts: &[String], https: Option<&str>) -> Result<(), String> {
    server::welcome(&q.host, None, hosts, https)?;
    let host = q.host.to_ascii_lowercase();
    match &q.origin {
        // https: from a proxy that adds it
        Some(o) if ["http", "https"].iter().any(|s| o.to_ascii_lowercase() == format!("{s}://{host}")) => Ok(()),
        None if q.method == "GET" => Ok(()),
        _ => Err("only Pyroclast's own page may do this".into()),
    }
}

const NOBODY_ELSE: &str = "Content-Security-Policy: default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'\r\nX-Content-Type-Options: nosniff\r\nX-Frame-Options: DENY\r\nReferrer-Policy: same-origin\r\nCross-Origin-Resource-Policy: same-origin\r\nCache-Control: no-store\r\n";
fn reply(s: &mut TcpStream, code: u16, kind: &str, body: &str, keep: bool) -> std::io::Result<()> { reply_with(s, code, kind, body, keep, "") }
/// `more`: further lines for the head.
fn reply_with(s: &mut TcpStream, code: u16, kind: &str, body: &str, keep: bool, more: &str) -> std::io::Result<()> {
    let challenge = if code == 401 { "WWW-Authenticate: Bearer\r\n" } else { "" };
    s.write_all(format!("HTTP/1.1 {code} {}\r\nContent-Type: {kind}; charset=utf-8\r\nContent-Length: {}\r\n{NOBODY_ELSE}{challenge}{more}Connection: {}\r\n\r\n{body}", reason(code), body.len(), if keep { "keep-alive" } else { "close" }).as_bytes())
}
/// The engine inherits the connections that are open when it starts (on Windows), so closing ours would not end them: the page would wait
/// for the end of an answer for ever. Hence the shutdown.
fn serve(s: TcpStream, ui: &Arc<Ui>) -> std::io::Result<()> {
    let end = s.try_clone()?;
    let r = requests(s, ui);
    let _ = end.shutdown(std::net::Shutdown::Write);
    r
}
fn requests(mut s: TcpStream, ui: &Arc<Ui>) -> std::io::Result<()> {
    s.set_nodelay(true)?;
    s.set_read_timeout(Some(Duration::from_secs(60)))?;
    s.set_write_timeout(Some(Duration::from_secs(60)))?;
    let local = server::local_peer(&s);
    let mut r = BufReader::new(s.try_clone()?);
    loop {
        let mut rq = match read_request(&mut r)? { Ok(q) => q, Err((code, why)) => return reply(&mut s, code, "text/plain", why, false) };
        let file = match rq.path.as_str() {
            "/" => Some(("text/html", include_str!("page/index.html"))),
            "/ui.css" => Some(("text/css", include_str!("page/ui.css"))),
            "/ui.js" => Some(("text/javascript", include_str!("page/ui.js"))),
            "/get.js" => Some(("text/javascript", include_str!("page/get.js"))),
            "/chat.js" => Some(("text/javascript", include_str!("page/chat.js"))),
            "/login.js" => Some(("text/javascript", include_str!("page/login.js"))),
            "/icon.svg" => Some(("image/svg+xml", include_str!("page/icon.svg"))),
            "/makers/tencent.svg" => Some(("image/svg+xml", include_str!("../../docs/img/makers/tencent.svg"))),
        "/makers/deepseek.svg" => Some(("image/svg+xml", include_str!("../../docs/img/makers/deepseek.svg"))),
            "/makers/gemma.svg" => Some(("image/svg+xml", include_str!("../../docs/img/makers/gemma.svg"))),
            "/makers/meta.svg" => Some(("image/svg+xml", include_str!("../../docs/img/makers/meta.svg"))),
            "/makers/mistral.svg" => Some(("image/svg+xml", include_str!("../../docs/img/makers/mistral.svg"))),
            "/makers/qwen.svg" => Some(("image/svg+xml", include_str!("../../docs/img/makers/qwen.svg"))),
            _ => None,
        };
        if let Some(f) = ui.front() {
            // connections from before the switch was turned off get no more answers either
            if !local && !f.open.load(SeqCst) { return reply(&mut s, 403, "text/plain", server::CLOSED, false); }
            if file.is_none() && !rq.path.starts_with("/api/") { rq.keep = false; return forward(&mut s, &rq, ui, f); }
        }
        if let Err(why) = ui.door.allowed(&rq) { return reply(&mut s, 403, "text/plain", &why, false); }
        if ui.front().is_none() && !ui_api_allowed(ui, &rq) {
            return reply(&mut s, 401, "application/json", "{\"error\":\"API key required\"}", false);
        }
        if let Some(f) = ui.front() {
            if let Some(key) = ui.api_key() {
                if f.login.gate(&mut s, &rq, &key)? { if rq.keep { continue; } return Ok(()); }
            }
        }
        if ui.served() && matches!(rq.path.as_str(), "/api/lan" | "/api/mirror") && !at_home(local, &rq) { return reply(&mut s, 400, "application/json", "{\"error\":\"This can only be switched on the PC that Pyroclast runs on.\"}", false); }
        match (rq.method.as_str(), file) {
            ("GET", Some((kind, text))) => reply(&mut s, 200, kind, text, rq.keep)?,
            ("POST", _) if rq.path == "/api/chat" => return chat(&mut s, &rq.body, ui),
            (m, _) => {
                let (code, body) = match answer(ui, m, &rq.path, &rq.body) { None => (404, "{\"error\":\"not found\"}".to_string()), Some(Ok(b)) => (200, b), Some(Err(e)) => (400, format!("{{\"error\":{}}}", q(&e))) };
                reply(&mut s, code, "application/json", &body, rq.keep)?
            }
        }
        if !rq.keep { return Ok(()); }
    }
}

fn api_key_json(ui: &Ui) -> String {
    let saved = ui.kept.lock().unwrap().api_key.clone();
    let running = ui.engine_present();
    let active = ui.active_api_key();
    let configured = ui.configured_api_key();
    let restart = running && !ui.api_key_override && configured != active;
    let active_key = active.as_deref().unwrap_or("");
    format!("{{\"api_key\":{},\"active_api_key\":{},\"override\":{},\"running\":{},\"active\":{},\"restart\":{},\"ui_auth\":{}}}", q(&saved), q(active_key), ui.api_key_override, running, running && active.is_some(), restart, ui.ui_auth_key().is_some())
}

/// Change the saved key and, when a model runs, its active key. A loopback
/// request through `serve --ui` may rotate a running engine even when its
/// launcher supplied the old key; Setup keeps the override rules.
fn change_api_key(ui: &Ui, body: &[u8], through_proxy: bool) -> Result<(), String> {
    let b = std::str::from_utf8(body).map_err(|e| e.to_string()).and_then(J::parse)?;
    let _operation = ui.key_operation.lock().unwrap();
    let key = b.get("api_key").and_then(J::str).ok_or("api_key must be text")?;
    let key = crate::server::parse_api_key(Some(key))?;
    if (through_proxy || !ui.api_key_override) && ui.engine_present() {
        if let Some(pid) = ui.current_engine_pid() {
            watch::set_api_key(ui, key.clone())?;
            ui.set_active_api_key_inner(pid, key.clone());
            ui.record_api_key(pid, key.as_deref());
        } else {
            ui.clear_active_api_key_inner();
            ui.set_ui_api_key_inner(key.clone());
        }
    } else if !ui.api_key_override {
        ui.clear_active_api_key_inner();
        ui.set_ui_api_key_inner(key.clone());
    }
    ui.remember(|k| k.api_key = key.unwrap_or_default());
    connect::sync(ui);
    Ok(())
}

/// The answers in JSON. None: there is no such question.
fn answer(ui: &Arc<Ui>, method: &str, path: &str, body: &[u8]) -> Option<Result<String, String>> {
    let sent = || std::str::from_utf8(body).map_err(|e| e.to_string()).and_then(J::parse);
    let done = |r: Result<(), String>| r.map(|_| "{}".to_string());
    Some(match (method, path) {
        ("GET", "/api/state") => Ok(watch::state(ui)),
        ("POST", "/api/closed") => { *ui.asked.lock().unwrap() = None; Ok("{}".into()) }
        ("GET", "/api/open") => Ok(format!("{{\"ui\":\"pyroclast\",\"open\":{}}}", watch::open(ui))),
        ("GET", "/api/models") => {
            let speeds = watch::speeds(ui);
            let (picked, sizes) = (ui.kept.lock().unwrap().folder.clone(), ui.sizes());
            let s = ui.scan.lock().unwrap();
            let folders: Vec<String> = s.folders.iter().map(|f| format!("{{\"path\":{},\"picked\":{},\"there\":{}}}", q(&f.to_string_lossy()), !picked.is_empty() && *f == PathBuf::from(&picked), f.is_dir())).collect();
            let list: Vec<String> = s.list.iter().map(|f| f.json(&settings::load(&ui.root, f.key()), speeds.get(&f.name).and_then(|s| s.write).map(|w| w.1), sizes)).collect();
            Ok(format!("{{\"busy\":{},\"folders\":[{}],\"models\":[{}]}}", s.busy, folders.join(","), list.join(",")))
        }
        ("GET", "/api/get") => {
            let ((card, ram), store) = (ui.sizes(), ui.store());
            Ok(format!("{{\"offers\":{},\"jobs\":{},\"folder\":{},\"room\":{},\"curl\":{},\"card\":{card},\"site\":{},\"mirrored\":{}}}", hub::Hub::offers(card, ram), ui.jobs.json(), q(&store.to_string_lossy()), hub::room(&store).map_or("null".into(), |r| r.to_string()), fetch::there(), q(&hub::site()), hub::mirrored()))
        }
        ("GET", "/api/get/jobs") => Ok(ui.jobs.json()),
        ("POST", "/api/get/search") => sent().and_then(|b| { let (card, ram) = ui.sizes(); ui.hub.search(&b, card, ram) }),
        ("POST", "/api/get/project") => sent().and_then(|b| { let (card, ram) = ui.sizes(); ui.hub.project(&b, card, ram) }),
        ("POST", "/api/get/plan") => sent().and_then(|b| { let (card, ram) = ui.sizes(); ui.hub.plan(&b, &ui.store(), card, ram) }),
        ("POST", "/api/get/start") => done(sent().and_then(|b| ui.hub.planned(&b)).and_then(|p| ui.jobs.add(&ui.root, p))),
        ("POST", "/api/get/change") => done(sent().and_then(|b| ui.jobs.change(&ui.root, &b))),
        ("POST", "/api/mirror") => done(sent().and_then(|b| {
            let at = hub::mirror(b.get("at").and_then(J::str).unwrap_or(""))?;
            if ui.jobs.busy() { return Err("Pause the downloads first.".into()); }
            ui.remember(|k| k.mirror = at.clone());
            hub::use_mirror(at);
            ui.hub.forget();
            ui.jobs.moved(&ui.root);
            Ok(())
        })),
        ("GET", "/api/options") => Ok(settings::options(&ui.limits())),
        ("GET", "/api/checks") => Ok(format!("[{}]", pc::checks(&ui.folders(), &ui.store()).iter().map(|c| c.json()).collect::<Vec<_>>().join(","))),
        ("GET", "/api/opencode") => Ok(connect::state(ui)),
        ("POST", "/api/opencode") => done(sent().and_then(|b| connect::switch(ui, b.get("on").is_some_and(J::is_true)))),
        ("GET", "/api/network") => Ok(format!("{{\"ips\":[{}]}}", pc::lan_ips().iter().map(|ip| q(&ip.to_string())).collect::<Vec<_>>().join(","))),
        ("GET", "/api/api-key") => Ok(api_key_json(ui)),
        ("POST", "/api/api-key") => change_api_key(ui, body, false).map(|_| api_key_json(ui)),
        ("GET", "/api/log") => { let l = |n: &str| keeper::tail(&ui.root, n, 200).iter().map(|x| q(x)).collect::<Vec<_>>().join(","); Ok(format!("{{\"engine\":[{}],\"server\":[{}]}}", l("engine.log"), l("server.log"))) }
        ("POST", "/api/web/search") => sent().and_then(|b| web::search(&b)),
        ("POST", "/api/web/open") => sent().and_then(|b| web::open(&b)),
        ("GET", "/api/chats") => Ok(chats::list(&ui.root)),
        ("POST", "/api/chats/open") => sent().and_then(|b| chats::open(&ui.root, &b)),
        ("POST", "/api/chats/save") => done(sent().and_then(|b| chats::save(&ui.root, &b))),
        ("POST", "/api/chats/delete") => done(sent().and_then(|b| chats::delete(&ui.root, &b))),
        ("POST", "/api/start") => done(sent().and_then(|b| ui.found(&b)).and_then(|f| ui.start(&f, None))),
        ("POST", "/api/stop") => done(ui.stop()),
        ("POST", "/api/models/look") => sent().and_then(|b| ui.found(&b)).map(|f| ui.look(&f).json(ui.runs(&f))),
        ("POST", "/api/models/delete") => done(sent().and_then(|b| { let r = ui.delete(&b); rescan(ui); r })),
        ("POST", "/api/scan") => { rescan(ui); Ok("{}".into()) }
        ("POST", "/api/folder") => done(sent().and_then(|b| {
            let path = b.get("path").and_then(J::str).unwrap_or("").trim().trim_matches('"').to_string();
            if !path.is_empty() && !(PathBuf::from(&path).is_absolute() && PathBuf::from(&path).is_dir()) { return Err("There is no such folder. Write the whole path, as the address bar of the file manager shows it.".into()); }
            ui.remember(|k| k.folder = path);
            rescan(ui);
            Ok(())
        })),
        ("POST", "/api/settings") => done(sent().and_then(|b| {
            let f = ui.found(&b)?;
            let old = settings::load(&ui.root, f.key());
            let new = settings::check(b.get("values").unwrap_or(&J::Null), f.verdict.kind.who(), &old, &ui.limits())?;
            settings::save(&ui.root, f.key(), &new)?;
            if b.get("restart").is_some_and(J::is_true) && ui.runs(&f) { ui.start(&f, Some(old)) } else { Ok(()) }
        })),
        ("POST", "/api/lan") => done(sent().and_then(|b| {
            let on = b.get("on").is_some_and(J::is_true);
            let way = server::Way::asked(&b, ui.front().map_or(ui.engine[0], |f| f.ports[0]))?;
            // here it is about this program, not about a model, and like all that was typed after `serve` it is not kept
            if ui.served() { return switch_lan(ui, on.then_some(way)); }
            let f = ui.found(&b)?;
            if on { way.addresses(lan_ips())?; }
            let s = J::parse(&watch::state(ui)).unwrap_or(J::Null);
            // a running model is switched at once; what is saved counts for the next start. It is always asked, whatever this page
            // last heard from it: a port must never stay open behind a page that says "Off".
            match s.get("engine").and_then(J::str) {
                Some("loading") => return Err("Wait for the model to finish loading.".into()),
                Some("ready") if !s.get("own").is_some_and(J::is_true) => return Err("This model was started by another program.".into()),
                Some("ready") => watch::set_lan(ui, on.then_some(way))?,
                _ => {}
            }
            settings::set_lan(&ui.root, f.key(), on, way)
        })),
        _ => return None,
    })
}

/// A request from the page's own chat.
fn chat(s: &mut TcpStream, body: &[u8], ui: &Ui) -> std::io::Result<()> {
    let port = ui.engine[0];
    // Starting a model can rotate the key, so read it when the request is relayed.
    let head = || format!("POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{}", ui.pass());
    if let Some(r) = &ui.router {
        return match router::engine(ui, r, s, body) { Ok((e, _place)) => relay(s, e, &head(), body), Err(None) => Ok(()), Err(Some((code, why))) => reply(s, code, "application/json", &format!("{{\"error\":{}}}", q(&why)), false) };
    }
    let Some(e) = watch::connect(port) else { return reply(s, 503, "application/json", "{\"error\":\"No model is running.\"}", false) };
    relay(s, e, &head(), body)
}
/// The engine's health describes its private listener. Answer with the public
/// served-UI listener instead, including a custom LAN way when there is one.
fn public_health(h: &str, f: &Served) -> (u16, String) {
    let Ok(mut j) = J::parse(h) else { return (503, h.into()) };
    let okay = j.get("status").and_then(J::str) == Some("ok");
    let way = f.lan.as_ref().map_or_else(|| server::Way::default(), |l| l.lock().unwrap().way);
    let port = way.port.unwrap_or(f.ports[0]);
    if let J::Obj(fields) = &mut j {
        for (key, value) in fields.iter_mut() {
            match key.as_str() {
                "lan" => *value = J::Bool(f.open.load(SeqCst)),
                "lan_control" => *value = J::Bool(f.lan.is_some()),
                "lan_bind" => *value = J::Str(way.ip.to_string()),
                "lan_port" => *value = J::Num(port.to_string()),
                _ => {}
            }
        }
    }
    (if okay { 200 } else { 503 }, j.python())
}
/// A request for the engine, as it came. While a model starts this waits until the engine takes requests, which then wait there, as without the page.
fn forward(s: &mut TcpStream, q: &Request, ui: &Ui, f: &Served) -> std::io::Result<()> {
    // the engine refuses other web pages itself; what is answered here must not reach them either
    if let Err(why) = server::welcome(&q.host, q.origin.as_deref(), &f.hosts, f.https.as_deref()) { return server::reply(s, None, 403, &server::fail("forbidden", &why)); }
    let expected = ui.api_key();
    if !server::knows_text(s, q, expected.as_deref())? { return Ok(()); }
    let path = q.path.strip_prefix("/v1").unwrap_or(&q.path); // as the engine reads it
    // A standalone page on this PC reaches the engine through this proxy.
    // Rotate here too, so the served UI does not keep the old key.
    if q.method == "POST" && path == "/_pyroclast/api-key" && server::at_home(server::local_peer(s), q) {
        return match change_api_key(ui, &q.body, true) {
            Ok(()) => server::reply(s, Some(q), 200, "{}"),
            Err(why) => server::reply(s, Some(q), 400, &server::fail("invalid_request_error", &why)),
        };
    }
    // what is only for programs on this PC: to the engine everybody would seem to be one
    if path.starts_with("/_pyroclast/") { return server::reply(s, Some(q), 404, &server::fail("not_found", "not found")); }
    let origin = q.origin.as_ref().map_or(String::new(), |o| format!("Origin: {o}\r\n"));
    // Starting a model can rotate the key, so read it when the request is relayed.
    let head = || format!("{} {}{}{} HTTP/1.1\r\nHost: {}\r\n{origin}{}", q.method, q.path, if q.query.is_empty() { "" } else { "?" }, q.query, q.host, ui.pass());
    if let Some(r) = &ui.router {
        if let Some((code, b)) = router::answer(ui, s, q, path, f.open.load(SeqCst)) { return server::reply(s, Some(q), code, &b); }
        if router::writes(q, path) {
            return match router::engine(ui, r, s, &q.body) { Ok((e, _place)) => relay(s, e, &head(), &q.body), Err(None) => Ok(()), Err(Some((code, why))) => server::reply(s, Some(q), code, &server::fail(if code == 400 { "invalid_request_error" } else { "unavailable_error" }, &why)) };
        }
    }
    // such as a chat that is being saved: the model stays until that is done
    let _held = ui.router.as_ref().filter(|_| q.method == "POST").map(router::Router::hold);
    let e = loop {
        if let Some(e) = watch::connect(ui.engine[0]) { break e; }
        let why = { let o = ui.own.lock().unwrap(); match o.phase { Phase::Loading | Phase::Ready => None, Phase::Crashed => Some(if server::free(q) { "the model has stopped with an error".into() } else { format!("the model has stopped with an error: {}", o.why) }), Phase::None => Some("no model is running: start one on Pyroclast's page".into()) } };
        if let Some(why) = why { return server::reply(s, Some(q), 503, &server::fail("unavailable_error", &why)); }
        if gone(s) { return Ok(()); }
        std::thread::sleep(Duration::from_millis(100));
    };
    // whether the network can reach us only we know
    if let Some(h) = (q.method == "GET" && path == "/health" && f.open.load(SeqCst)).then(|| watch::ask(ui.engine[0], "/health")).flatten().filter(|h| watch::ours(h).is_some()) {
        let (code, body) = public_health(&h, f);
        return server::reply(s, Some(q), code, &body);
    }
    relay(s, e, &head(), &q.body)
}
/// Hands a request to the engine and its answer back as it comes. If the client goes away, so does the request.
fn relay(s: &mut TcpStream, mut e: TcpStream, head: &str, body: &[u8]) -> std::io::Result<()> {
    e.set_nodelay(true)?;
    e.write_all(format!("{head}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len()).as_bytes())?;
    e.write_all(body)?;
    e.set_read_timeout(Some(Duration::from_millis(250)))?;
    let mut b = [0u8; 16 << 10];
    loop {
        match e.read(&mut b) {
            Ok(0) => return Ok(()),
            Ok(n) => s.write_all(&b[..n])?,
            Err(x) if matches!(x.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => if gone(s) { return Ok(()); },
            Err(x) => return Err(x),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn ask(method: &str, host: &str, origin: Option<&str>) -> bool { allowed(&Request { method: method.into(), path: "/".into(), query: String::new(), origin: origin.map(|o| o.into()), host: host.into(), bearer: None, cookie: String::new(), keep: true, body: vec![] }, 8090).is_ok() }

    fn test_ui(root: std::path::PathBuf, tx: Sender<keeper::Do>) -> Arc<Ui> {
        Arc::new(Ui { door: Door::Here(1), engine: vec![1], api: "127.0.0.1:1".into(), typed: Typed::default(), root, extra: None, beside: None, card: None, keeper: Mutex::new(tx), own: Mutex::default(), seen: Mutex::default(), scan: Mutex::default(), kept: Mutex::default(), api_key: None, api_key_override: false, active: Mutex::default(), key_operation: Mutex::default(), asked: Mutex::default(), connections: AtomicUsize::new(0), hub: Default::default(), jobs: Default::default(), link: Mutex::default(), router: None })
    }

    #[test] fn api_key_is_saved_and_validated() {
        let root = std::env::temp_dir().join(format!("pyroclast-ui-{}-key", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let (tx, _rx) = channel();
        let ui = test_ui(root.clone(), tx);
        assert!(answer(&ui, "GET", "/api/api-key", b"").unwrap().unwrap().contains("\"api_key\":\"\""));
        assert!(answer(&ui, "POST", "/api/api-key", br#"{"api_key":"secret"}"#).unwrap().unwrap().contains("\"api_key\":\"secret\""));
        assert_eq!(ui.api_key().as_deref(), Some("secret"));
        assert!(std::fs::read_to_string(root.join("ui.json")).unwrap().contains("\"api_key\": \"secret\""));
        assert!(answer(&ui, "POST", "/api/api-key", br#"{"api_key":"two words"}"#).unwrap().is_err());
        assert_eq!(ui.api_key().as_deref(), Some("secret"));
        assert!(answer(&ui, "POST", "/api/api-key", br#"{"api_key":""}"#).unwrap().unwrap().contains("\"api_key\":\"\""));
        assert_eq!(ui.api_key(), None);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test] fn api_key_response_includes_the_active_engine_key() {
        let root = std::env::temp_dir().join(format!("pyroclast-ui-{}-active-key-response", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let (tx, _rx) = channel();
        let ui = test_ui(root.clone(), tx);
        ui.set_active_api_key(42, Some("flag-key".into()));
        ui.seen.lock().unwrap().up = true;
        let body = answer(&ui, "GET", "/api/api-key", b"").unwrap().unwrap();
        assert!(body.contains("\"api_key\":\"\""), "{body}");
        assert!(body.contains("\"active_api_key\":\"flag-key\""), "{body}");
        assert!(body.contains("\"active\":true"), "{body}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test] fn an_empty_override_does_not_use_the_saved_key() {
        let root = std::env::temp_dir().join(format!("pyroclast-ui-{}-empty-key", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let (tx, _rx) = channel();
        let mut ui = test_ui(root.clone(), tx);
        Arc::get_mut(&mut ui).unwrap().api_key_override = true;
        ui.remember(|k| k.api_key = "saved".into());
        assert_eq!(ui.configured_api_key(), None);
        assert_eq!(ui.api_key(), None);
        assert!(answer(&ui, "GET", "/api/api-key", b"").unwrap().unwrap().contains("\"override\":true"));
        ui.set_active_api_key(42, Some("engine".into()));
        ui.seen.lock().unwrap().up = true;
        assert_eq!(ui.api_key().as_deref(), Some("engine"));
        let _ = std::fs::remove_dir_all(&root);
    }

    fn key_note_json(pid: u32, key: &str) -> String {
        let mut fields = vec![("pid".into(), J::Num(pid.to_string())), ("api_key".into(), J::Str(key.into()))];
        if let Some(identity) = Ui::process_start(pid) { fields.push(("process_started".into(), J::Str(identity))); }
        J::Obj(fields).python()
    }

    #[test] fn launcher_key_belongs_to_one_process() {
        let root = std::env::temp_dir().join(format!("pyroclast-ui-{}-launched-key", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("logs")).unwrap();
        let (tx, _rx) = channel();
        let ui = test_ui(root.clone(), tx);
        let pid = std::process::id();
        let other = pid.wrapping_add(1);
        std::fs::write(root.join("logs/start.json"), key_note_json(pid, "secret")).unwrap();
        assert_eq!(ui.launched_api_key(pid), Some(Some("secret".into())));
        assert_eq!(ui.launched_api_key(other), None);
        ui.record_api_key(pid, Some("rotated"));
        assert_eq!(ui.launched_api_key(pid), Some(Some("rotated".into())));
        assert!(std::fs::read_to_string(root.join("logs/start.json")).unwrap().contains("rotated"));
        // Test the launcher note on its own, without the newer rotation record.
        let _ = std::fs::remove_file(root.join("logs/active-key.json"));
        std::fs::write(root.join("logs/start.json"), key_note_json(pid, "")).unwrap();
        assert_eq!(ui.launched_api_key(pid), Some(None));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test] fn direct_rotation_is_remembered_without_a_launcher_note() {
        let root = std::env::temp_dir().join(format!("pyroclast-ui-{}-direct-key", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("logs")).unwrap();
        let (tx, _rx) = channel();
        let ui = test_ui(root.clone(), tx);
        let pid = std::process::id();
        let other = pid.wrapping_add(1);
        assert_eq!(ui.launched_api_key(pid), None);
        ui.record_api_key(pid, Some("new"));
        assert_eq!(ui.launched_api_key(pid), Some(Some("new".into())));
        assert!(!root.join("logs/start.json").exists());
        // The launcher can write its original note after a live rotation.
        std::fs::write(root.join("logs/start.json"), key_note_json(pid, "original")).unwrap();
        assert_eq!(ui.launched_api_key(pid), Some(Some("new".into())));
        ui.record_api_key(pid, None);
        assert_eq!(ui.launched_api_key(pid), Some(None));
        // A note for another process is not overwritten by a direct engine.
        std::fs::write(root.join("logs/start.json"), key_note_json(other, "other")).unwrap();
        ui.record_api_key(pid, Some("newest"));
        assert_eq!(ui.launched_api_key(pid), Some(Some("newest".into())));
        assert!(std::fs::read_to_string(root.join("logs/start.json")).unwrap().contains(&other.to_string()));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test] fn a_key_record_from_another_process_generation_is_ignored() {
        let root = std::env::temp_dir().join(format!("pyroclast-ui-{}-process-generation", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("logs")).unwrap();
        let (tx, _rx) = channel();
        let ui = test_ui(root.clone(), tx);
        let pid = std::process::id();
        let Some(identity) = Ui::process_start(pid) else { return };
        let note = J::Obj(vec![
            ("pid".into(), J::Num(pid.to_string())),
            ("api_key".into(), J::Str("old process".into())),
            ("key_generation".into(), J::Num("99".into())),
            ("process_started".into(), J::Str(format!("{identity}-old"))),
        ]);
        std::fs::write(root.join("logs/active-key.json"), note.python()).unwrap();
        std::fs::write(root.join("logs/start.json"), key_note_json(pid, "launcher")).unwrap();
        assert_eq!(ui.launched_api_key(pid), Some(Some("launcher".into())));
        // A stale launcher note without process identity is not trusted either.
        std::fs::write(root.join("logs/start.json"), format!(r#"{{"pid":{pid},"api_key":"stale"}}"#)).unwrap();
        assert_eq!(ui.launched_api_key(pid), None);
        let _ = std::fs::remove_dir_all(&root);
    }

    fn api_request(path: &str, authorization: Option<&str>) -> Request {
        Request { method: "GET".into(), path: path.into(), query: String::new(), origin: None, host: "127.0.0.1:8090".into(), bearer: authorization.and_then(|a| a.strip_prefix("Bearer ")).map(str::to_owned), cookie: String::new(), keep: false, body: vec![] }
    }

    #[test] fn ui_api_auth_follows_the_current_key() {
        let root = std::env::temp_dir().join(format!("pyroclast-ui-{}-auth", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let (tx, _rx) = channel();
        let ui = test_ui(root.clone(), tx);
        ui.set_ui_api_key(Some("secret".into()));
        for path in ["/api/state", "/api/api-key", "/api/chat"] {
            assert!(!ui_api_allowed(&ui, &api_request(path, None)), "{path}");
            assert!(!ui_api_allowed(&ui, &api_request(path, Some("Bearer wrong"))), "{path}");
            assert!(ui_api_allowed(&ui, &api_request(path, Some("Bearer secret"))), "{path}");
        }
        for path in ["/api/open", "/api/closed", "/", "/ui.js"] {
            assert!(ui_api_allowed(&ui, &api_request(path, None)), "{path}");
        }
        ui.set_ui_api_key(None);
        assert!(ui_api_allowed(&ui, &api_request("/api/state", None)));
        assert!(ui_api_allowed(&ui, &api_request("/api/state", Some("Bearer anything"))));
        ui.remember(|k| k.api_key = "saved".into());
        ui.set_active_api_key(42, Some("engine".into()));
        let (pid, key, known) = ui.active_key_snapshot();
        assert_eq!(pid, Some(42));
        assert_eq!(key.as_deref(), Some("engine"));
        assert!(known);
        ui.clear_active_api_key();
        let (pid, key, known) = ui.active_key_snapshot();
        assert_eq!((pid, key, known), (None, None, false));
        assert_eq!(ui.ui_auth_key().as_deref(), Some("saved"));
        let _ = std::fs::remove_dir_all(&root);
    }
    #[test] fn only_the_own_page() {
        for h in ["127.0.0.1:8090", "localhost:8090", "LOCALHOST:8090"] { assert!(ask("GET", h, None), "{h}"); }
        for h in ["", "127.0.0.1", "127.0.0.1:8091", "evil.example:8090", "127.0.0.1.evil.example:8090", "localhost.evil.example:8090", "192.168.1.5:8090", "[::1]:8090"] { assert!(!ask("GET", h, None), "{h}"); }
        for (h, o) in [("127.0.0.1:8090", "http://127.0.0.1:8090"), ("localhost:8090", "http://localhost:8090")] { assert!(ask("POST", h, Some(o)) && ask("GET", h, Some(o)), "{o}"); }
        assert!(!ask("POST", "127.0.0.1:8090", None)); // a browser always says where a POST comes from
        for o in ["null", "https://evil.example", "http://127.0.0.1", "http://127.0.0.1:3000", "https://127.0.0.1:8090", "http://localhost:8090", "http://127.0.0.1:8090.evil.example", ""] {
            assert!(!ask("POST", "127.0.0.1:8090", Some(o)) && !ask("GET", "127.0.0.1:8090", Some(o)), "{o}");
        }
        assert!(!ask("OPTIONS", "127.0.0.1:8090", None));
    }
    #[test] fn served_only_to_its_own_page() {
        let mine = ["llm.lan".to_string()];
        let ask = |method: &str, host: &str, origin: Option<&str>| invited(&Request { method: method.into(), path: "/".into(), query: String::new(), origin: origin.map(|o| o.into()), host: host.into(), bearer: None, cookie: String::new(), keep: true, body: vec![] }, &mine, Some("node.example")).is_ok();
        for h in ["127.0.0.1:8083", "localhost:8083", "192.168.1.5:8080", "[fe80::1]:8080", "llm.lan", "LLM.lan:8080", "node.example"] {
            assert!(ask("GET", h, None) && ask("POST", h, Some(&format!("http://{h}"))) && ask("GET", h, Some(&format!("http://{h}"))), "{h}");
            assert!(!ask("POST", h, None) && !ask("OPTIONS", h, None), "{h}"); // a browser always says where a POST comes from
            for o in ["null", "", "https://evil.example", "http://192.168.1.66", "http://192.168.1.5", "http://192.168.1.5:3000", "http://127.0.0.1:3000", "http://192.168.1.5:8080.evil.example"] { assert!(!ask("POST", h, Some(o)) && !ask("GET", h, Some(o)), "{h} {o}"); }
        }
        assert!(ask("POST", "node.example", Some("https://node.example")) && ask("POST", "llm.lan", Some("https://llm.lan"))); // behind a proxy
        // a name that was pointed at this PC, though its page asks "itself"
        for h in ["", "evil.example:8080", "192.168.1.5.evil.example:8080", "x.llm.lan", "node.example.evil"] { assert!(!ask("GET", h, None) && !ask("POST", h, Some(&format!("http://{h}"))), "{h}"); }
    }
    /// Without anything behind it.
    pub(super) fn bare(door: Door, engine: u16, key: Option<Key>) -> Ui {
        let key = key.map(|k| k.text().to_owned());
        Ui { door, engine: vec![engine], api: "127.0.0.1:1".into(), typed: Typed::default(), root: std::env::temp_dir().join(format!("pyroclast-ui-{}-bare", std::process::id())), extra: None, beside: None, card: None, keeper: Mutex::new(channel().0), own: Mutex::default(), seen: Mutex::default(), scan: Mutex::default(), kept: Mutex::default(), api_key: key.clone(), api_key_override: key.is_some(), active: Mutex::new(ActiveKey { key: key.clone(), ui_auth: key, ..ActiveKey::default() }), key_operation: Mutex::default(), asked: Mutex::default(), connections: AtomicUsize::new(0), hub: Default::default(), jobs: Default::default(), link: Mutex::default(), router: None }
    }
    /// `serve --ui` before an engine that answers with what it was asked: how to ask it.
    fn served(key: Option<&str>, open: bool) -> impl Fn(&str, &str, &str, &str) -> (u16, String) {
        let engine = TcpListener::bind("127.0.0.1:0").unwrap();
        let (listen, inner) = (TcpListener::bind("127.0.0.1:0").unwrap(), engine.local_addr().unwrap().port());
        std::thread::spawn(move || for s in engine.incoming() {
            let mut s = s.unwrap();
            let q = read_request(&mut BufReader::new(s.try_clone().unwrap())).unwrap().unwrap();
            let b = format!("ENGINE {} {} key={}", q.method, q.path, q.bearer.unwrap_or_default());
            write!(s, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{b}", b.len()).unwrap();
        });
        let port = listen.local_addr().unwrap().port();
        let key = key.map(|k| Key::new(k.into()).unwrap());
        let ui = Arc::new(bare(Door::Served(Served::new(vec![], None, &[port], open, key.is_some())), inner, key));
        std::thread::spawn(move || accept(&ui, listen));
        move |method, path, more, body| {
            let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
            let origin = if method == "POST" { format!("Origin: http://127.0.0.1:{port}\r\n") } else { String::new() };
            write!(s, "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{origin}{more}Connection: close\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
            let mut t = String::new();
            s.read_to_string(&mut t).unwrap();
            (t[9..12].parse().unwrap(), t)
        }
    }
    #[test] fn nobody_gets_past_the_key() {
        let ask = served(Some("the-right-key"), false);
        let page = |c: &str| ask("GET", "/", c, "");
        // before the login: the page for it and what that is made of, and nothing else
        assert!(page("").1.contains("id=\"login\"") && !page("").1.contains("/ui.js"));
        for p in ["/ui.css", "/login.js", "/icon.svg"] { assert_eq!(ask("GET", p, "", "").0, 200, "{p}"); }
        for p in ["/ui.js", "/chat.js", "/api/state", "/api/chats", "/api/log", "/api/open"] { assert_eq!(ask("GET", p, "", "").0, 401, "{p}"); }
        for p in ["/api/chat", "/api/start", "/api/stop", "/api/models/delete", "/api/lan", "/api/chats/open"] { let (code, text) = ask("POST", p, "", "{}"); assert!(code == 401 && !text.contains("ENGINE"), "{p}"); }
        // the key itself opens no page: only the login does
        assert_eq!(ask("GET", "/api/state", "Authorization: Bearer the-right-key\r\n", "").0, 401);
        for b in ["{\"key\":\"the-wrong-key\"}", "{\"key\":\"\"}", "{}", "x"] { let (code, text) = ask("POST", "/api/login", "", b); assert!(code == 401 && !text.contains("Set-Cookie"), "{b}"); }
        let (code, text) = ask("POST", "/api/login", "", "{\"key\":\"the-right-key\"}");
        let set = text.lines().find_map(|l| l.strip_prefix("Set-Cookie: ")).unwrap();
        assert!(code == 200 && set.contains("HttpOnly") && set.contains("SameSite=Lax") && !set.contains("the-right-key"));
        let cookie = format!("Cookie: {}\r\n", set.split(';').next().unwrap());
        assert!(page(&cookie).1.contains("/ui.js") && ask("GET", "/api/state", &cookie, "").1.contains("\"login\":true"));
        assert!(ask("POST", "/api/chat", &cookie, "{}").1.contains("ENGINE POST /v1/chat/completions key=the-right-key"));
        // programs: with the key, not with the cookie
        for more in ["", &cookie, "Authorization: Bearer the-wrong-key\r\n", "Authorization: the-right-key\r\n"] { let (code, text) = ask("GET", "/v1/models", more, ""); assert!(code == 401 && !text.contains("ENGINE"), "{more}"); }
        let key = "Authorization: bearer the-right-key\r\n";
        assert!(ask("GET", "/v1/models", key, "").1.contains("ENGINE GET /v1/models key=the-right-key"));
        assert!(ask("GET", "/health", "", "").1.contains("ENGINE GET /health"));
        // to the engine we would look like somebody at this PC
        // other web pages learn nothing, not even why there is no answer
        let (code, text) = ask("GET", "/v1/models", &format!("{key}Origin: https://evil.example\r\n"), "");
        assert!(code == 403 && !text.contains("ENGINE") && !text.contains("Access-Control-Allow-Origin"));
        for p in ["/_pyroclast/lan", "/v1/_pyroclast/lan"] { let (code, text) = ask("POST", p, key, "{\"on\":true}"); assert!(code == 404 && !text.contains("ENGINE"), "{p}"); }
        // A local standalone page rotates through the served UI, not a 404.
        for p in ["/_pyroclast/api-key", "/v1/_pyroclast/api-key"] {
            let (code, text) = ask("POST", p, key, "{\"api_key\":\"the-right-key\"}");
            assert_eq!(code, 200, "{p}: {text}");
        }
        assert_eq!(ask("POST", "/api/logout", &cookie, "").0, 200);
        assert!(page(&cookie).1.contains("id=\"login\"") && ask("GET", "/api/state", &cookie, "").0 == 401);
    }
    #[test] fn without_a_key_nobody_is_asked() {
        for open in [false, true] {
            let ask = served(None, open);
            assert!(ask("GET", "/", "", "").1.contains("/ui.js"));
            let state = ask("GET", "/api/state", "", "").1;
            assert!(state.contains("\"login\":false") && state.contains(&format!("\"lan\":{open},\"lan_control\":{}", !open)));
            assert!(ask("GET", "/v1/models", "", "").1.contains("ENGINE GET /v1/models key="));
            assert_eq!(ask("POST", "/api/login", "", "{\"key\":\"x\"}").0, 404);
        }
    }
    #[test] fn served_health_reports_the_public_lan_port() {
        let f = Served::new(vec![], None, &[8080], true, false);
        let h = r#"{"status":"ok","engine":"pyroclast","lan":false,"lan_control":false,"lan_bind":"0.0.0.0","lan_port":18083}"#;
        let (code, body) = public_health(h, &f);
        assert_eq!(code, 200);
        let j = J::parse(&body).unwrap();
        assert!(j.get("lan").is_some_and(J::is_true));
        assert!(!j.get("lan_control").is_some_and(J::is_true));
        assert_eq!(j.get("lan_bind").and_then(J::str), Some("0.0.0.0"));
        assert_eq!(j.get("lan_port").and_then(J::num), Some(8080.0));
    }
    #[test] fn starts_only_what_was_found() {
        let (tx, _rx) = channel();
        let verdict = models::Verdict { kind: models::Kind::Muse, ok: false, why: "no".into(), detail: String::new() };
        let one = models::Found { id: "00ff".into(), file: "m.gguf".into(), parts: vec![("m.gguf".into(), 1)], name: "m".into(), title: "m".into(), quant: String::new(), bits: None, bytes: 1, known: None, pictures: false, verdict };
        let root = std::env::temp_dir().join(format!("pyroclast-ui-{}-none", std::process::id()));
        let ui = Arc::new(Ui { root, scan: Mutex::new(Scan { list: vec![one], ..Scan::default() }), keeper: Mutex::new(tx), ..bare(Door::Here(1), 1, None) });
        let start = |b: &str| answer(&ui, "POST", "/api/start", b.as_bytes()).unwrap().unwrap_err();
        for b in [r#"{"id":"C:\\Windows\\notepad.exe"}"#, r#"{"id":"m.gguf"}"#, r#"{"id":"../m"}"#, r#"{"id":""}"#, r#"{"path":"m.gguf"}"#, "{}"] { assert!(start(b).contains("no longer there"), "{b}"); }
        assert_eq!(start(r#"{"id":"00ff"}"#), "no"); // found, but it cannot run
        // nothing is deleted without the list that was shown
        let delete = |b: &str| ui.delete(&J::parse(b).unwrap()).unwrap_err();
        for b in [r#"{"id":"m.gguf"}"#, r#"{"id":"C:\\Windows\\notepad.exe"}"#, "{}"] { assert!(delete(b).contains("no longer there"), "{b}"); }
        for b in [r#"{"id":"00ff"}"#, r#"{"id":"00ff","ticket":""}"#, r#"{"id":"00ff","ticket":"0000000000000000"}"#] { assert!(delete(b).contains("nothing was deleted"), "{b}"); }
        assert!(answer(&ui, "POST", "/api/folder", br#"{"path":"models"}"#).unwrap().is_err()); // no relative paths
        assert!(answer(&ui, "GET", "/api/start", b"{}").is_none() && answer(&ui, "GET", "/ui.json", b"").is_none());
    }
}
