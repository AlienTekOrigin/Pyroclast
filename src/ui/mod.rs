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
pub(crate) mod fetch;
mod history;
mod hub;
mod insight;
mod jobs;
mod keeper;
mod login;
mod models;
mod news;
pub(crate) mod pc;
pub use pc::room;
mod remove;
mod rest;
mod router;
mod sensors;
pub(crate) mod settings;
mod watch;
mod web;
pub use pc::lan_ips;

use crate::json::{q, J};
use crate::key::{Held, Key};
use crate::logging;
use crate::server::{self, at_home, gone, read_head, reason, Request};
use keeper::{Do, Own, Phase, Start};
use std::io::{BufReader, Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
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
        [include_str!("page/index.html"), include_str!("page/ui.css"), include_str!("page/ui.js"), include_str!("page/get.js"), include_str!("page/chat.js"), include_str!("page/news.js")].hash(&mut h);
        h.finish()
    })
}
/// What the page remembers: a folder with models that the user named, the mirror that models come from (empty: Hugging Face), the API key that was saved there, the model that ran last (id and name), and what the user wants to hear of new versions. In ui.json.
#[derive(Default, Clone, PartialEq)]
struct Kept { folder: String, mirror: String, key: String, last: (String, String), news: news::Choice }
/// The models that were found, and where was looked.
#[derive(Default)]
struct Scan { busy: bool, folders: Vec<PathBuf>, list: Vec<models::Found> }

/// Who may open the page. `Here`: only this PC, on this port. `Served`: whoever reaches the server (serve --ui).
enum Door { Here(u16), Served(Served) }
/// The page on the server's address: under an address, a name that the user trusts (--hosts) or the one from Tailscale. `lan`, `open`: as in the server
/// itself, whose own doors stay shut here, or there would be a way past this program. `login`: only asked for while there is a key.
struct Served { hosts: Vec<String>, https: Option<String>, ports: Vec<u16>, open: AtomicBool, lan: Option<Mutex<server::Lan>>, login: login::Login }
impl Served {
    fn new(hosts: Vec<String>, https: Option<String>, ports: &[u16], open: bool) -> Served {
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
    /// What the engine wants to see, and with `serve --ui` this program too.
    key: Held,
    typed: Typed,
    /// The folder of pyroclast.ps1 and pyroclast.sh, with settings.json and logs.
    root: PathBuf,
    /// PYROCLAST_DOWNLOADS, or downloads below an explicitly named data root. Without either, keep the native fallback.
    downloads: Option<PathBuf>,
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
    asked: Mutex<Option<Instant>>,
    connections: Arc<server::Seats>,
    hub: hub::Hub,
    jobs: jobs::Jobs,
    /// Taken before `scan`, if both are needed.
    link: Mutex<connect::Link>,
    /// --router
    router: Option<router::Router>,
    /// --unload-after
    rest: Option<rest::Rest>,
    news: news::News,
    /// Set when this program is to go on as another version: the model that is to start again, or nothing.
    closing: Mutex<Option<String>>,
}

pub fn run(a: &crate::Args) -> Result<(), String> {
    let port: u16 = a.num("port", PORT)?;
    let engine = match a.str("engine-port") { None => PORTS.to_vec(), Some(p) => p.split(',').map(|p| p.trim().parse().map_err(|_| format!("--engine-port: '{p}' is not a port"))).collect::<Result<_, _>>()? };
    let browser = match a.str("browser").unwrap_or("on") { "on" => true, "off" => false, x => return Err(format!("--browser {x}: it is on or off")) };
    // a script started an engine and wants it to be seen: no second page beside an open one, no window, and this program ends when it is not needed
    let aside = match a.str("aside").unwrap_or("off") { "on" => true, "off" => false, x => return Err(format!("--aside {x}: it is on or off")) };
    let extra = extra(a)?;
    let url = format!("http://127.0.0.1:{port}");
    // started by the version before, which may still be closing its port
    let resume = std::env::var(crate::manage::RESUME).ok();
    std::env::remove_var(crate::manage::RESUME);
    let mut tries = if resume.is_some() { 40 } else { 0 };
    while tries > 0 && TcpListener::bind(("127.0.0.1", port)).is_err() { tries -= 1; std::thread::sleep(Duration::from_millis(250)); }
    let listen = match TcpListener::bind(("127.0.0.1", port)) {
        Ok(l) => l,
        // started a second time: show the page that is there
        Err(_) if there(port).is_some() => {
            let open = aside && there(port).is_some_and(|s| s.contains("\"open\":true"));
            logging::info(format!("The page is there already: {url}"));
            if browser && !open { pc::open(&url); }
            return Ok(());
        }
        Err(e) => return Err(format!("port {port}: {e}\nAnother program uses it. Choose another one with --port N")),
    };
    let api = format!("127.0.0.1:{}", engine[0]);
    let ui = begin(Door::Here(port), engine, api, Held::of(a)?, Typed::default(), extra, None, false, None)?;
    if aside { let u = ui.clone(); go("aside", move || leave(&u))?; }
    logging::info(format!("Pyroclast {}: {url}", crate::VERSION));
    if !aside { logging::info("This window belongs to the page. Closing it (or Ctrl+C) also stops the model that was started there."); }
    if browser && !pc::open(&url) { logging::warn("No browser could be opened. Open the address above yourself."); }
    if let Some(id) = resume.filter(|id| !id.is_empty()) { let u = ui.clone(); go("resume", move || start_again(&u, &id))?; }
    accept(&ui, listen);
    ui.connections.clear();
    let model = ui.closing.lock().unwrap().take().unwrap_or_default();
    crate::manage::again(&model)
}

/// `pyroclast serve --ui`: the page and the engine's API on the same address and ports.
pub fn front(a: &crate::Args, ports: &[u16], hosts: Vec<String>, lan: bool, way: server::Way, key: Held) -> Result<(), String> {
    let ip = server::address(a.str("bind").unwrap_or("127.0.0.1"), CAN, key.get().is_some())?;
    let (extra, https) = (extra(a)?, crate::tailscale_host(a.str("tailscale"))?);
    let router = a.str("router") == Some("on");
    let rest = a.str("unload-after").map(|_| a.num("unload-after", 0.0f64)).transpose()?.map(|m| Duration::from_secs_f64(m * 60.0));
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
    let mut options: Vec<(String, String)> = a.opt.iter().filter(|o| !["ui", "router", "unload-after", "port", "bind", "lan", "lan-bind", "lan-port", "api-key", "models", "model"].contains(&o.0.as_str())).map(|(k, v)| (k.clone(), v.clone())).collect();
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
    let mut served = Served::new(hosts, https, ports, !ip.is_loopback());
    if let Some(l) = &mut served.lan { l.get_mut().unwrap().way = way; }
    let door = Door::Served(served);
    let ui = begin(door, vec![inner], api, key, typed, extra, beside, router, rest)?;
    logging::info(format!("Pyroclast {}: the page http://{}, for other programs http://{1}/v1{}", crate::VERSION, ui.api, if ui.key.get().is_some() { ", both with your key" } else { "" }));
    match first { Some(s) => ui.tell(|t| Do::Start(Box::new(s), t))?, None if router => logging::info(format!("Every request names its model, which is loaded when it is needed: http://{}/v1/models lists them.", ui.api)), None => logging::info("No model was named with --model: choose one on the page.") }
    if lan { if let Err(why) = switch_lan(&ui, Some(way)) { logging::warn(format!("no LAN access: {why}")); } }
    let main = open.remove(0);
    for l in open { let u = ui.clone(); go("http accept", move || accept(&u, l))?; }
    accept(&ui, main);
    Ok(())
}

/// With --router no model is named, and what counts for one model alone comes from its settings.
fn alone(a: &crate::Args) -> Result<(), String> {
    if a.str("model").is_some() { return Err("--router and --model do not go together: with --router every request names its model".into()); }
    let known = |k: &str| ["ui", "router", "unload-after", "port", "bind", "lan", "lan-bind", "lan-port", "api-key", "models"].contains(&k) || keeper::FOR_ALL.contains(&k);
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
/// PYROCLAST_DOWNLOADS overrides the data root's downloads folder. Without it, use DATA/downloads.
fn download_path(named: Option<&PathBuf>, dedicated: Option<PathBuf>) -> Option<PathBuf> {
    dedicated.or_else(|| named.map(|d| d.join("downloads")))
}
/// That folder, or else the one with the start scripts or the program.
fn root() -> Result<PathBuf, String> {
    if let Some(d) = data() { return Ok(d); }
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    Ok(exe.ancestors().find(|d| d.join("pyroclast.ps1").is_file() || d.join("pyroclast.sh").is_file()).or(exe.parent()).unwrap_or(&exe).to_path_buf())
}
/// The key that was saved on the page. A file that is there but cannot be read is an error: without one, everybody would be let in.
pub fn saved_key() -> Result<Option<Key>, String> { key_in(&root()?) }
fn key_in(root: &std::path::Path) -> Result<Option<Key>, String> {
    let file = root.join("ui.json");
    let wrong = |e: String| format!("{}, which may hold your API key: {e}", file.display());
    let text = match std::fs::read_to_string(&file) { Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None), r => r.map_err(|e| wrong(e.to_string()))? };
    Key::or_none(J::parse(&text).map_err(wrong)?.get("key").and_then(J::str).unwrap_or("").into()).map_err(wrong)
}
/// Everything behind the page: who looks after the engine, who watches it, the downloads and the first look for models.
fn begin(door: Door, engine: Vec<u16>, api: String, key: Held, typed: Typed, extra: Option<PathBuf>, beside: Option<PathBuf>, router: bool, rest: Option<Duration>) -> Result<Arc<Ui>, String> {
    let (named, root) = (data(), root()?);
    let downloads = download_path(named.as_ref(), std::env::var_os("PYROCLAST_DOWNLOADS").filter(|d| !d.is_empty()).map(PathBuf::from));
    if let Some(d) = &named { std::fs::create_dir_all(d).map_err(|e| format!("PYROCLAST_DATA={}: {e}", d.display()))?; }
    if let Some(d) = &downloads {
        if let Err(e) = std::fs::create_dir_all(d) {
            eprintln!("Could not create downloads folder {}: {e}; using the existing model folders", d.display());
        }
    }
    let (kept, link, news) = (Kept::load(&root), connect::Link::load(&root), news::News::load(&root));
    hub::use_mirror(mirror(&kept)?);
    let (tx, rx) = channel();
    let ui = Arc::new(Ui { door, engine, api, key, typed, root, downloads, extra, beside, card: pc::card(), keeper: Mutex::new(tx), own: Mutex::default(), seen: Mutex::default(), scan: Mutex::default(), kept: Mutex::new(kept), asked: Mutex::default(), connections: Default::default(), hub: Default::default(), jobs: Default::default(), link: Mutex::new(link), router: router.then(Default::default), rest: rest.map(rest::Rest::new), news, closing: Mutex::default() });
    ui.jobs.load(&ui.root);
    let u = ui.clone(); go("keeper", move || keeper::run(&u, rx))?;
    let u = ui.clone(); go("watch", move || watch::run(&u))?;
    let u = ui.clone(); go("downloads", move || jobs::Jobs::run(&u))?;
    if ui.rest.is_some() { let u = ui.clone(); go("rest", move || rest::run(&u))?; }
    let u = ui.clone(); go("news", move || news::run(&u))?;
    rescan(&ui);
    Ok(ui)
}

/// Serves whoever comes, until `Ui::close`.
fn accept(ui: &Arc<Ui>, listen: TcpListener) {
    for s in listen.incoming() {
        if ui.closing.lock().unwrap().is_some() { return; }
        let Ok(s) = s else { std::thread::sleep(Duration::from_millis(50)); continue };
        meet(ui, s);
    }
}
fn meet(ui: &Arc<Ui>, s: TcpStream) {
    let Some(seat) = ui.connections.take(&s) else { return }; // dropping it closes it
    let u = ui.clone();
    let _ = go("http", move || { let _ = serve(s, &seat, &u); });
}
/// Opens the page and the API to this PC's network, or closes them again: --lan, and the switch on the page.
fn switch_lan(ui: &Arc<Ui>, way: Option<server::Way>) -> Result<(), String> {
    let (Some(f), u) = (ui.front(), ui.clone()) else { return Err("this is not the server".into()) };
    server::switch_ports(&f.lan, &f.open, &f.ports, way, lan_ips, &server::others(CAN, ui.key.get().is_some()), move |s| meet(&u, s))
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
        Kept { folder: s("folder"), mirror: s("mirror"), key: s("key"), last: (s("last_id"), s("last_name")), news: news::Choice::load(&j) }
    }
    fn json(&self) -> String { format!("{{\n  \"folder\": {},\n  \"mirror\": {},\n  \"key\": {},\n  \"last_id\": {},\n  \"last_name\": {},\n  {}\n}}", q(&self.folder), q(&self.mirror), q(&self.key), q(&self.last.0), q(&self.last.1), self.news.json()) }
}
impl Ui {
    fn front(&self) -> Option<&Served> { match &self.door { Door::Served(f) => Some(f), Door::Here(_) => None } }
    fn served(&self) -> bool { self.front().is_some() }
    /// The line by which the engine knows us.
    fn pass(&self) -> String { self.key.get().map_or(String::new(), |k| k.line()) }
    /// Another key, or none, for the page, for the model that runs and for all that start later. The keeper calls this, so no model starts meanwhile.
    fn change_key(&self, new: Option<Key>) -> Result<(), String> {
        if self.key.typed { return Err("Pyroclast was started with an API key, which decides this.".into()); }
        let ours = matches!(self.own.lock().unwrap().phase, Phase::Loading | Phase::Ready);
        let (up, theirs) = { let s = self.seen.lock().unwrap(); (s.up, s.theirs().is_some()) };
        if up && !ours && !theirs { return Err("This model was started by another program.".into()); }
        let text = new.as_ref().map_or(String::new(), |k| k.text().into());
        let old = std::mem::replace(&mut self.kept.lock().unwrap().key, text.clone());
        let done = self.save().and_then(|_| if ours || up { watch::set_key(self, &text) } else { Ok(()) });
        if done.is_err() { self.kept.lock().unwrap().key = old; let _ = self.save(); return done; }
        self.key.set(new);
        if let Some(f) = self.front() { f.login.forget(); }
        Ok(())
    }
    fn save(&self) -> Result<(), String> { settings::replace_private(&self.root.join("ui.json"), &self.kept.lock().unwrap().json()) }
    fn remember(&self, change: impl FnOnce(&mut Kept)) {
        let mut k = self.kept.lock().unwrap();
        let before = k.clone();
        change(&mut k);
        let new = *k != before;
        drop(k);
        if new { let _ = self.save(); }
    }
    fn folders(&self) -> Vec<PathBuf> {
        let picked = self.kept.lock().unwrap().folder.clone();
        let mut all = models::usual();
        for f in self.extra.iter().chain(&self.beside).cloned().chain((!picked.is_empty()).then(|| picked.into())) { if !all.contains(&f) { all.push(f); } }
        if let Some(d) = &self.downloads {
            if d.is_dir() && !all.contains(d) { all.push(d.clone()); }
        }
        all
    }
    /// Where downloads go: the folder the user named, else --models, else PYROCLAST_DOWNLOADS, else the downloads folder below an explicitly named data root,
    /// else the first of the usual ones, else a new one: beside Pyroclast's folder, as in the docs, or in it if it holds nothing but the program.
    fn store(&self) -> PathBuf { self.store_with(models::usual()) }
    fn store_with(&self, usual: Vec<PathBuf>) -> PathBuf {
        let picked = PathBuf::from(self.kept.lock().unwrap().folder.clone());
        if picked.is_dir() { return picked; }
        if let Some(f) = self.extra.iter().cloned().next() { return f; }
        if let Some(d) = &self.downloads {
            if d.is_dir() { return d.clone(); }
        }
        if let Some(f) = usual.into_iter().chain(self.beside.clone()).next() { return f; }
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
    /// Lets `accept` return. `model`: what runs again afterwards, or nothing.
    fn close(&self, model: String) {
        *self.closing.lock().unwrap() = Some(model);
        if let Door::Here(port) = self.door { let _ = TcpStream::connect(("127.0.0.1", port)); }
    }
    fn stop(&self) -> Result<(), String> {
        if let Some(r) = &self.router { r.stopped(); }
        if let Some(r) = &self.rest { r.forget(); }
        self.tell(Do::Stop)
    }
    fn start(&self, f: &models::Found, undo: Option<settings::Chosen>) -> Result<(), String> {
        if !f.verdict.ok { return Err(f.verdict.why.clone()); }
        let s = Start { id: f.id.clone(), name: f.name.clone(), model: f.model(), key: f.key().into(), typed: false, undo, again: false };
        if let Some(r) = &self.rest { r.forget(); }
        self.tell(|t| Do::Start(Box::new(s), t))
    }
    /// The same for a model that a request wants: if it only rests, as it was started before.
    fn wake(&self, f: &models::Found) -> Result<(), String> {
        let Some(s) = self.rest.as_ref().and_then(|r| r.asleep()).filter(|s| s.id == f.id) else { return self.start(f, None) };
        let done = self.tell(|t| Do::Start(Box::new(s), t));
        if let Some(r) = &self.rest { r.forget(); }
        done
    }
}

/// Starts the model that ran before an update, as soon as it has been found.
fn start_again(ui: &Arc<Ui>, id: &str) {
    while ui.scan.lock().unwrap().busy { std::thread::sleep(Duration::from_millis(200)); }
    let f = ui.scan.lock().unwrap().list.iter().find(|f| f.id == id).cloned();
    if let Some(f) = f { if let Err(why) = ui.start(&f, None) { logging::warn(format!("{} did not start again: {why}", f.name)); } }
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
    s.write_all(format!("HTTP/1.1 {code} {}\r\nContent-Type: {kind}; charset=utf-8\r\nContent-Length: {}\r\n{NOBODY_ELSE}{more}Connection: {}\r\n\r\n{body}", reason(code), body.len(), if keep { "keep-alive" } else { "close" }).as_bytes())
}
/// The engine inherits the connections that are open when it starts (on Windows), so closing ours would not end them: the page would wait
/// for the end of an answer for ever. Hence the shutdown.
fn serve(s: TcpStream, seat: &server::Seat, ui: &Arc<Ui>) -> std::io::Result<()> {
    let end = pc::twin(&s)?;
    let r = requests(s, seat, ui);
    let _ = end.shutdown(std::net::Shutdown::Write);
    r
}
fn requests(mut s: TcpStream, seat: &server::Seat, ui: &Arc<Ui>) -> std::io::Result<()> {
    s.set_nodelay(true)?;
    s.set_read_timeout(Some(Duration::from_secs(60)))?;
    s.set_write_timeout(Some(Duration::from_secs(60)))?;
    let local = server::local_peer(&s);
    let mut r = BufReader::new(pc::twin(&s)?);
    loop {
        seat.waits();
        let (mut rq, body) = match read_head(&mut r)? { Ok(x) => x, Err((code, why)) => return reply(&mut s, code, "text/plain", why, false) };
        let file = match rq.path.as_str() {
            "/" => Some(("text/html", include_str!("page/index.html"))),
            "/ui.css" => Some(("text/css", include_str!("page/ui.css"))),
            "/ui.js" => Some(("text/javascript", include_str!("page/ui.js"))),
            "/get.js" => Some(("text/javascript", include_str!("page/get.js"))),
            "/news.js" => Some(("text/javascript", include_str!("page/news.js"))),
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
        // the body only of what will not be refused below
        let keep = file.is_none() && match ui.front() {
            Some(f) if !local && !f.open.load(SeqCst) => false,
            Some(f) if !rq.path.starts_with("/api/") => server::heard(&rq, &f.hosts, f.https.as_deref(), ui.key.get().as_deref()),
            f => ui.door.allowed(&rq).is_ok() && f.is_none_or(|f| ui.key.get().is_none() || f.login.hears(&rq, body.len)),
        };
        body.read(&mut r, &mut rq, keep)?;
        if !seat.served() { return Ok(()); }
        if let Some(f) = ui.front() {
            // connections from before the switch was turned off get no more answers either
            if !local && !f.open.load(SeqCst) { return reply(&mut s, 403, "text/plain", server::CLOSED, false); }
            if file.is_none() && !rq.path.starts_with("/api/") { rq.keep = false; return forward(&mut s, &rq, ui, f); }
        }
        if let Err(why) = ui.door.allowed(&rq) { return reply(&mut s, 403, "text/plain", &why, false); }
        if let Some((f, key)) = ui.front().zip(ui.key.get()) {
            if f.login.gate(&mut s, &rq, &key)? { if rq.keep { continue; } return Ok(()); }
        }
        if ui.served() && matches!(rq.path.as_str(), "/api/lan" | "/api/mirror" | "/api/key" | "/api/news/choose" | "/api/news/install") && !at_home(local, &rq) { return reply(&mut s, 400, "application/json", "{\"error\":\"This can only be switched on the PC that Pyroclast runs on.\"}", false); }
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
        ("GET", "/api/log") => { let l = |n: &str| keeper::tail(&ui.root, n, 200).iter().map(|x| q(x)).collect::<Vec<_>>().join(","); Ok(format!("{{\"engine\":[{}],\"server\":[{}]}}", l("engine.log"), l("server.log"))) }
        ("POST", "/api/web/search") => sent().and_then(|b| web::search(&b)),
        ("POST", "/api/web/open") => sent().and_then(|b| web::open(&b)),
        ("GET", "/api/chats") => Ok(chats::list(&ui.root)),
        ("POST", "/api/chats/open") => sent().and_then(|b| chats::open(&ui.root, &b)),
        ("POST", "/api/chats/save") => done(sent().and_then(|b| chats::save(&ui.root, &b))),
        ("POST", "/api/chats/delete") => done(sent().and_then(|b| chats::delete(&ui.root, &b))),
        ("POST", "/api/start") => done(sent().and_then(|b| ui.found(&b)).and_then(|f| ui.start(&f, None))),
        ("POST", "/api/stop") => done(ui.stop()),
        ("GET", "/api/news") => Ok(news::json(ui)),
        ("POST", "/api/news/choose") => done(sent().and_then(|b| news::choose(ui, &b))),
        ("POST", "/api/news/install") => done(sent().and_then(|b| news::install(ui, &b))),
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
        ("POST", "/api/key") => done(sent().and_then(|b| {
            let new = Key::or_none(b.get("key").and_then(J::str).ok_or("There is no key in this request.")?.trim().into())?;
            ui.tell(|t| Do::Key(new, t))?;
            connect::sync(ui); // opencode has to send it too
            Ok(())
        })),
        _ => return None,
    })
}

/// A request from the page's own chat.
fn chat(s: &mut TcpStream, body: &[u8], ui: &Ui) -> std::io::Result<()> {
    let port = ui.engine[0];
    let head = format!("POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{}", ui.pass());
    if let Some(r) = &ui.router {
        return match router::engine(ui, r, s, body) { Ok((e, _place)) => relay(s, e, &head, body), Err(None) => Ok(()), Err(Some((code, why))) => reply(s, code, "application/json", &format!("{{\"error\":{}}}", q(&why)), false) };
    }
    let Some(e) = watch::connect(port) else { return reply(s, 503, "application/json", "{\"error\":\"No model is running.\"}", false) };
    relay(s, e, &head, body)
}
/// A request for the engine, as it came. While a model starts this waits until the engine takes requests, which then wait there, as without the page.
fn forward(s: &mut TcpStream, q: &Request, ui: &Ui, f: &Served) -> std::io::Result<()> {
    // the engine refuses other web pages itself; what is answered here must not reach them either
    if let Err(why) = server::welcome(&q.host, q.origin.as_deref(), &f.hosts, f.https.as_deref()) { return server::reply(s, None, 403, &server::fail("forbidden", &why)); }
    if !server::knows(s, q, ui.key.get().as_deref())? { return Ok(()); }
    let path = q.path.strip_prefix("/v1").unwrap_or(&q.path); // as the engine reads it
    // what is only for programs on this PC: to the engine everybody would seem to be one
    if path.starts_with("/_pyroclast/") { return server::reply(s, Some(q), 404, &server::fail("not_found", "not found")); }
    let origin = q.origin.as_ref().map_or(String::new(), |o| format!("Origin: {o}\r\n"));
    let head = format!("{} {}{}{} HTTP/1.1\r\nHost: {}\r\n{origin}{}", q.method, q.path, if q.query.is_empty() { "" } else { "?" }, q.query, q.host, ui.pass());
    if let Some(r) = &ui.router {
        if let Some((code, b)) = router::answer(ui, s, q, path, f.open.load(SeqCst)) { return server::reply(s, Some(q), code, &b); }
        if router::writes(q, path) {
            return match router::engine(ui, r, s, &q.body) { Ok((e, _place)) => relay(s, e, &head, &q.body), Err(None) => Ok(()), Err(Some((code, why))) => server::reply(s, Some(q), code, &server::fail(if code == 400 { "invalid_request_error" } else { "unavailable_error" }, &why)) };
        }
    }
    if let Some((code, b)) = rest::answer(ui, q, path, f.open.load(SeqCst)) { return server::reply(s, Some(q), code, &b); }
    if router::writes(q, path) {
        match rest::engine(ui, s) { Some(Ok((e, _place))) => return relay(s, e, &head, &q.body), Some(Err(None)) => return Ok(()), Some(Err(Some((code, why)))) => return server::reply(s, Some(q), code, &server::fail("unavailable_error", &why)), None => {} }
    }
    // such as a chat that is being saved: the model stays until that is done
    let _held = rest::line(ui).filter(|_| q.method == "POST").map(router::Router::hold);
    let e = loop {
        if let Some(e) = watch::connect(ui.engine[0]) { break e; }
        let why = { let o = ui.own.lock().unwrap(); match o.phase { Phase::Loading | Phase::Ready => None, Phase::Crashed => Some(if server::free(q) { "the model has stopped with an error".into() } else { format!("the model has stopped with an error: {}", o.why) }), Phase::None => Some("no model is running: start one on Pyroclast's page".into()) } };
        if let Some(why) = why { return server::reply(s, Some(q), 503, &server::fail("unavailable_error", &why)); }
        if gone(s) { return Ok(()); }
        std::thread::sleep(Duration::from_millis(100));
    };
    // whether the network can reach us only we know
    if let Some(h) = (q.method == "GET" && path == "/health" && f.open.load(SeqCst)).then(|| watch::ask(ui.engine[0], "/health")).flatten().filter(|h| watch::ours(h).is_some()) {
        return server::reply(s, Some(q), if h.starts_with("{\"status\":\"ok\"") { 200 } else { 503 }, &h.replace("\"lan\":false", "\"lan\":true"));
    }
    relay(s, e, &head, &q.body)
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
        Ui { door, engine: vec![engine], api: "127.0.0.1:1".into(), key: Held::new(key), typed: Typed::default(), root: std::env::temp_dir().join(format!("pyroclast-ui-{}-bare", std::process::id())), downloads: None, extra: None, beside: None, card: None, keeper: Mutex::new(channel().0), own: Mutex::default(), seen: Mutex::default(), scan: Mutex::default(), kept: Mutex::default(), asked: Mutex::default(), connections: Default::default(), hub: Default::default(), jobs: Default::default(), link: Mutex::default(), router: None, rest: None, news: Default::default(), closing: Mutex::default() }
    }
    fn download_fixture(name: &str) -> (PathBuf, PathBuf, PathBuf) {
        let root = std::env::temp_dir().join(format!("pyroclast-ui-{}-{}", name, std::process::id()));
        let downloads = root.join("downloads");
        let models = root.join("models");
        std::fs::create_dir_all(&downloads).unwrap();
        std::fs::create_dir_all(&models).unwrap();
        (root, downloads, models)
    }
    #[test] fn dedicated_download_path_overrides_data_root() {
        let (root, downloads, models) = download_fixture("dedicated-downloads");
        let dedicated = root.join("dedicated");
        std::fs::create_dir_all(&dedicated).unwrap();
        assert_eq!(download_path(Some(&root), Some(dedicated.clone())), Some(dedicated.clone()));
        assert_eq!(download_path(Some(&root), None), Some(downloads));
        assert_eq!(download_path(None, None), None);
        let ui = Ui { root: root.clone(), downloads: Some(dedicated.clone()), beside: Some(models.clone()), ..bare(Door::Here(1), 1, None) };
        assert_eq!(ui.store_with(vec![models]), dedicated.clone());
        assert!(ui.folders().contains(&dedicated));
        let _ = std::fs::remove_dir_all(root);
    }

    #[test] fn downloads_use_the_data_root_before_model_folders() {
        let (root, downloads, models) = download_fixture("data-downloads");
        let ui = Ui { root: root.clone(), downloads: Some(downloads.clone()), beside: Some(models.clone()), ..bare(Door::Here(1), 1, None) };
        assert_eq!(ui.store_with(vec![models]), downloads);
        assert!(ui.folders().contains(&downloads));
        let _ = std::fs::remove_dir_all(root);
    }
    #[test] fn no_data_root_keeps_the_model_folder_fallback() {
        let (root, _, models) = download_fixture("native-downloads");
        let ui = Ui { root: root.clone(), downloads: None, beside: Some(models.clone()), ..bare(Door::Here(1), 1, None) };
        assert_eq!(ui.store_with(vec![models.clone()]), models);
        let _ = std::fs::remove_dir_all(root);
    }
    #[test] fn models_option_still_chooses_the_download_folder() {
        let (root, downloads, models) = download_fixture("models-option");
        let chosen = root.join("chosen");
        std::fs::create_dir_all(&chosen).unwrap();
        let ui = Ui { root: root.clone(), downloads: Some(downloads), extra: Some(chosen.clone()), beside: Some(models.clone()), ..bare(Door::Here(1), 1, None) };
        assert_eq!(ui.store_with(vec![models]), chosen);
        let _ = std::fs::remove_dir_all(root);
    }
    #[test] fn ui_folder_still_chooses_the_download_folder() {
        let (root, downloads, models) = download_fixture("ui-folder");
        let picked = root.join("picked");
        std::fs::create_dir_all(&picked).unwrap();
        let kept = Kept { folder: picked.to_string_lossy().into_owned(), ..Kept::default() };
        let ui = Ui { root: root.clone(), downloads: Some(downloads), kept: Mutex::new(kept), beside: Some(models.clone()), ..bare(Door::Here(1), 1, None) };
        assert_eq!(ui.store_with(vec![models]), picked);
        let _ = std::fs::remove_dir_all(root);
    }
    /// `serve --ui` before an engine that answers with what it was asked: how to ask it.
    fn served(key: Option<&str>, open: bool) -> impl Fn(&str, &str, &str, &str) -> (u16, String) {
        let engine = TcpListener::bind("127.0.0.1:0").unwrap();
        let (listen, inner) = (TcpListener::bind("127.0.0.1:0").unwrap(), engine.local_addr().unwrap().port());
        std::thread::spawn(move || for s in engine.incoming() {
            let mut s = s.unwrap();
            let q = server::read_request(&mut BufReader::new(pc::twin(&s).unwrap())).unwrap().unwrap();
            let b = format!("ENGINE {} {} key={}", q.method, q.path, q.bearer.unwrap_or_default());
            write!(s, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{b}", b.len()).unwrap();
        });
        let port = listen.local_addr().unwrap().port();
        let key = key.map(|k| Key::new(k.into()).unwrap());
        let ui = Arc::new(bare(Door::Served(Served::new(vec![], None, &[port], open)), inner, key));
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
    /// The scripts of the page share their names: one that is declared twice stops the whole second file.
    #[test] fn no_name_stands_in_two_scripts() {
        let mut all = std::collections::HashMap::new();
        for (file, text) in [("ui.js", include_str!("page/ui.js")), ("get.js", include_str!("page/get.js")), ("chat.js", include_str!("page/chat.js")), ("news.js", include_str!("page/news.js"))] {
            for l in text.lines() {
                let l = l.strip_prefix("async ").unwrap_or(l);
                // `let a = f(x, y), b = 2;` declares a and b: what stands in brackets or quotes does not count
                let (mut deep, mut quote, mut bare) = (0, None, String::new());
                let Some(rest) = ["function ", "let ", "const "].iter().find_map(|k| l.strip_prefix(k)) else { continue };
                for c in rest.chars() {
                    if let Some(x) = quote { if c == x { quote = None; } continue; }
                    match c { '"' | '`' | '\'' => quote = Some(c), '(' | '[' | '{' => deep += 1, ')' | ']' | '}' => deep -= 1, ';' if deep == 0 => break, _ if deep == 0 => bare.push(c), _ => {} }
                }
                for n in bare.split(',').filter_map(|x| x.split_whitespace().next()).filter(|n| n.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')) {
                    if let Some(other) = all.insert(n.to_string(), file) { assert_eq!(other, file, "{n} stands in {other} and {file}"); }
                }
            }
        }
        assert!(all.len() > 100);
    }
    #[test] fn slow_clients_keep_nobody_from_the_page() {
        let listen = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listen.local_addr().unwrap().port();
        let ui = Arc::new(bare(Door::Here(port), 1, None));
        std::thread::spawn(move || accept(&ui, listen));
        let _slow: Vec<_> = (0..64).map(|_| { let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap(); s.write_all(b"GET / HTTP/1.1\r\nX: ").unwrap(); s }).collect();
        for _ in 0..3 {
            let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
            let mut t = String::new();
            let _ = write!(s, "GET / HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n").and_then(|_| s.read_to_string(&mut t));
            assert!(t.starts_with("HTTP/1.1 200"), "{t:?}");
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
        assert_eq!(ask("POST", "/api/logout", &cookie, "").0, 200);
        assert!(page(&cookie).1.contains("id=\"login\"") && ask("GET", "/api/state", &cookie, "").0 == 401);
    }
    #[test] fn a_key_can_be_saved_and_changed() {
        let root = std::env::temp_dir().join(format!("pyroclast-ui-{}-key", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let ui = |typed: bool| { let mut u = Ui { root: root.clone(), ..bare(Door::Served(Served::new(vec![], None, &[1], false)), 1, None) }; u.key.typed = typed; u };
        let key = |k: &str| Key::or_none(k.into()).unwrap();
        let (one, saved) = (ui(false), || key_in(&root).unwrap().map(|k| k.text().to_string()));
        assert_eq!(saved(), None);
        one.change_key(key("the-first-key")).unwrap();
        assert!(one.key.get().unwrap().is("the-first-key") && saved().as_deref() == Some("the-first-key") && Kept::load(&root).key == "the-first-key");
        // a model runs, but does not take the new key: everything stays as it was
        one.own.lock().unwrap().phase = Phase::Ready;
        assert!(one.change_key(key("the-second-key")).is_err() && one.key.get().unwrap().is("the-first-key") && saved().as_deref() == Some("the-first-key"));
        one.own.lock().unwrap().phase = Phase::None;
        one.remember(|k| k.folder = "x".into());
        assert_eq!(saved().as_deref(), Some("the-first-key")); // other changes leave it alone
        assert!(ui(true).change_key(None).is_err()); // typed: that one counts
        one.change_key(None).unwrap();
        assert!(one.key.get().is_none() && saved().is_none());
        for bad in ["{", "{\"key\":\"two words\"}"] { std::fs::write(root.join("ui.json"), bad).unwrap(); assert!(key_in(&root).is_err(), "{bad}"); }
        let _ = std::fs::remove_dir_all(root);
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
    #[test] fn starts_only_what_was_found() {
        let (tx, _rx) = channel();
        let verdict = models::Verdict { kind: models::Kind::Muse, ok: false, why: "no".into(), detail: String::new() };
        let one = models::Found { id: "00ff".into(), file: "m.gguf".into(), parts: vec![("m.gguf".into(), 1)], name: "m".into(), title: "m".into(), quant: String::new(), bits: None, bytes: 1, known: None, loras: vec![], pictures: false, verdict };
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
