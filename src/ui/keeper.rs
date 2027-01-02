// The engine as a child process: one thread starts it, notices when it ends and stops it. An engine that
// somebody else started it only touches if that is this very program too (pyroclast.ps1, opencode). The logs go where pyroclast.ps1 puts them.
use super::{insight, settings, watch, Typed, Ui};
use crate::key::Key;
use std::io::Write;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Phase { None, Loading, Ready, Crashed }
/// What the page may know about our child. `why`: what it said before it ended; `note`: what we did about that.
#[derive(Clone)]
pub struct Own { pub phase: Phase, pub what: Start, pub since: Instant, pub why: String, pub note: String, /// counts the starts
    pub serial: u64, pub pid: u32 }
impl Default for Own { fn default() -> Own { Own { phase: Phase::None, what: Start::default(), since: Instant::now(), why: String::new(), note: String::new(), serial: 0, pid: 0 } } }

/// `model`: what follows --model. `key`: its name in settings.json. `typed`: exactly as it was typed after `serve --ui`, without the settings of the
/// page. `undo`: the settings before, if new ones are being tried. `again`: the second try after the graphics driver gave up.
#[derive(Clone, Default)]
pub struct Start { pub id: String, pub name: String, pub model: String, pub key: String, pub typed: bool, pub undo: Option<settings::Chosen>, pub again: bool }
pub enum Do { Start(Box<Start>, Sender<Result<(), String>>), Stop(Sender<Result<(), String>>), Key(Option<Key>, Sender<Result<(), String>>) }

const LAST: usize = 14; // lines of the log that are shown when it has crashed

/// Options after `serve --ui` that are about this PC and the server, not about one model: they hold for every model that is started on the page.
pub const FOR_ALL: [&str; 7] = ["gpu", "hosts", "progress", "simd", "slot-save-path", "system-append", "tailscale"];
/// What the engine is started with. What was typed holds for the model it was typed for; what is chosen on the page counts more, once the page starts it.
fn arguments(typed: &Typed, what: &Start, chosen: &settings::Chosen) -> Vec<String> {
    let named = !typed.id.is_empty() && what.id == typed.id;
    let mut all: Vec<(String, String)> = typed.options.iter().filter(|o| named || FOR_ALL.contains(&o.0.as_str())).cloned().collect();
    let page = if what.typed { vec![] } else { settings::args(chosen) };
    for c in page.chunks(2) {
        let name = c[0].trim_start_matches("--");
        match all.iter_mut().find(|o| o.0 == name) { Some(o) => o.1 = c[1].clone(), None => all.push((name.into(), c[1].clone())) }
    }
    ["serve".into(), "--model".into(), what.model.clone()].into_iter().chain(all.into_iter().flat_map(|(k, v)| [format!("--{k}"), v])).collect()
}
/// With `serve --ui` what the engine says still appears in the terminal. `at`: how far that is, once we have started one.
fn echo(ui: &Ui, at: &mut Option<[u64; 2]>) {
    let Some(at) = at.as_mut().filter(|_| ui.served()) else { return };
    // the engine says where it listens itself; others find it at our address
    let mut new = |i: usize, name: &str| insight::new_lines(&ui.root.join("logs").join(name), &mut at[i]).replace(&format!("127.0.0.1:{}", ui.engine[0]), &ui.api);
    let mut new = |i, name| crate::logging::shown(&new(i, name));
    let (err, out) = (new(0, "engine.log"), new(1, "server.log"));
    let _ = std::io::stderr().write_all(err.as_bytes());
    let _ = std::io::stdout().write_all(out.as_bytes()).and_then(|_| std::io::stdout().flush());
}

/// Runs for as long as the program: on Linux the child ends with the thread that started it.
pub fn run(ui: &Ui, todo: Receiver<Do>) {
    let (mut child, mut told) = (None::<Child>, None);
    loop {
        echo(ui, &mut told);
        match todo.recv_timeout(Duration::from_millis(250)) {
            Ok(Do::Start(s, tell)) => { stop(&mut child); let r = end_theirs(ui).and_then(|_| start(ui, *s, String::new(), &mut child, &mut told)); if r.is_err() { ui.own.lock().unwrap().phase = Phase::None; } let _ = tell.send(r); }
            Ok(Do::Stop(tell)) => {
                // after a crash this puts the message away
                let mut own = ui.own.lock().unwrap();
                let ours = child.is_some() || own.phase == Phase::Crashed;
                if ours { own.phase = Phase::None; }
                drop(own);
                let r = if ours { Ok(()) } else { end_theirs(ui).and_then(|any| if any { Ok(()) } else { Err("Nothing that this page can stop is running.".into()) }) };
                stop(&mut child);
                let _ = tell.send(r);
            }
            Ok(Do::Key(k, tell)) => { let _ = tell.send(ui.change_key(k)); }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return stop(&mut child),
        }
        let Some(Ok(Some(code))) = child.as_mut().map(|c| c.try_wait()) else { continue };
        child = None;
        // pyroclast.ps1 or opencode stopped it to start another one: that is no crash
        if super::pc::sent_away(&code) { ui.own.lock().unwrap().phase = Phase::None; continue; }
        let log = tail(&ui.root, "engine.log", 200);
        // 0 to 3 are its own ways to end; with any other, something has ended it in the middle of its work
        let spoke = matches!(code.code(), Some(0..=3));
        let why = reason(&log, spoke).unwrap_or_else(|| format!("It ended without a word ({code}).{}", super::pc::who_ends_like_that(&code)));
        let own = ui.own.lock().unwrap().clone();
        // The graphics driver did not cope with so much page-locked RAM (issue 48), and the next start takes less. One more try, not several: it might be something else.
        if own.phase == Phase::Loading && !own.what.again && log.iter().any(|l| l.contains(crate::pins::AGAIN)) {
            let note = "The graphics driver gave up because too much RAM was page-locked for it. Pyroclast has started the model again with less, and will remember that for this PC.".to_string();
            if start(ui, Start { again: true, ..own.what.clone() }, note, &mut child, &mut told).is_ok() { continue; }
        }
        // new settings it does not start with: back to those before
        if let (Phase::Loading, Some(old)) = (own.phase, own.what.undo.clone()) {
            let again = settings::save(&ui.root, &own.what.key, &old).and_then(|_| start(ui, Start { undo: None, ..own.what }, format!("The model did not start with the new settings, so the ones before are back. Reason: {why}"), &mut child, &mut told));
            if again.is_ok() { continue; }
        }
        let mut own = ui.own.lock().unwrap();
        (own.phase, own.why) = (Phase::Crashed, why);
    }
}

/// Ends an engine that a script started, if there is one. Whether there was one.
fn end_theirs(ui: &Ui) -> Result<bool, String> {
    let Some(pid) = ui.seen.lock().unwrap().theirs() else { return Ok(false) };
    super::pc::end(pid)?;
    watch::gone(&mut ui.seen.lock().unwrap());
    Ok(true)
}
fn stop(child: &mut Option<Child>) { if let Some(mut c) = child.take() { let _ = c.kill(); let _ = c.wait(); } }

fn start(ui: &Ui, what: Start, note: String, child: &mut Option<Child>, told: &mut Option<[u64; 2]>) -> Result<(), String> {
    for &p in &ui.engine {
        match watch::ask(p, "/health") {
            Some(b) if watch::ours(&b).is_some() => return Err("Pyroclast is running already, started in another way. Stop it there first: two do not fit on the card.".into()),
            Some(_) => return Err(format!("Another program uses port {p}, which Pyroclast needs. Close that program first.")),
            None => {}
        }
    }
    let logs = ui.root.join("logs");
    let file = |n: &str| { let f = logs.join(format!("{n}.log")); let _ = std::fs::rename(&f, logs.join(format!("{n}.prev.log"))); std::fs::File::create(&f).map_err(|e| format!("{}: {e}", f.display())) };
    std::fs::create_dir_all(&logs).map_err(|e| format!("{}: {e}", logs.display()))?;
    echo(ui, told); // the last words of the one before
    *told = Some([0; 2]);
    let (out, err) = (file("server")?, file("engine")?);
    // PYROCLAST_UI_ENGINE: another program in place of this one, its words separated by |, for tests without a graphics card
    let other = std::env::var("PYROCLAST_UI_ENGINE").unwrap_or_default();
    let mut c = if other.is_empty() { Command::new(std::env::current_exe().map_err(|e| e.to_string())?) } else { let mut w = other.split('|'); let mut c = Command::new(w.next().unwrap_or_default()); c.args(w); c };
    let mut chosen = settings::load(&ui.root, &what.key);
    if ui.served() { chosen.retain(|c| !settings::LAN.contains(&c.0.as_str())); c.env(crate::server::BEHIND, "1"); } // the network is our business then
    if !crate::logging::enabled(crate::logging::Level::Info) { c.env(crate::logging::LEVEL, "info"); } // the page reads how far it is and how fast it was
    if let Some(k) = ui.key.get() { c.env("PYROCLAST_API_KEY", k.text()); } // not among the options, which every user of this PC can see
    let args = arguments(&ui.typed, &what, &chosen);
    // the other parts of a split model may lie in any folder of the page, unless it was said where
    let places = std::env::join_paths(ui.folders()).ok().filter(|_| !args.iter().any(|a| a == "--parts"));
    c.args(args);
    if let Some(places) = places { c.arg("--parts").arg(places); }
    if ui.engine != super::PORTS { c.args(["--port", &ui.engine.iter().map(|p| p.to_string()).collect::<Vec<_>>().join(",")]); }
    if !ui.served() { c.current_dir(&ui.root); } // else paths that were typed mean the folder we were started in
    c.stdin(Stdio::null()).stdout(out).stderr(err);
    super::pc::prepare(&mut c);
    let new = super::pc::spawn(&mut c).map_err(|e| format!("the engine could not be started: {e}"))?;
    super::pc::leash(&new);
    let pid = new.id();
    *child = Some(new);
    ui.remember(|k| k.last = (what.id.clone(), what.name.clone()));
    let mut own = ui.own.lock().unwrap();
    watch::gone(&mut ui.seen.lock().unwrap()); // what is known is about the one before
    *own = Own { phase: Phase::Loading, what, since: Instant::now(), why: String::new(), note, serial: own.serial + 1, pid };
    Ok(())
}

/// The last lines of a log, without colours.
pub fn tail(root: &Path, name: &str, lines: usize) -> Vec<String> {
    use std::io::{Read, Seek, SeekFrom};
    let mut b = vec![];
    if let Ok(mut f) = std::fs::File::open(root.join("logs").join(name)) {
        let n = f.metadata().map_or(0, |m| m.len());
        let _ = f.seek(SeekFrom::Start(n.saturating_sub(64 << 10))).and_then(|_| f.take(64 << 10).read_to_end(&mut b));
    }
    let text = String::from_utf8_lossy(&b);
    let all: Vec<String> = text.lines().map(bare).filter(|l| !l.trim().is_empty()).collect();
    all[all.len().saturating_sub(lines)..].to_vec()
}
/// Without escape sequences such as \x1b[31m.
fn bare(l: &str) -> String {
    let mut out = String::new();
    let mut c = l.trim_end().chars();
    while let Some(x) = c.next() {
        if x == '\x1b' { if c.next() == Some('[') { for y in c.by_ref() { if ('@'..='~').contains(&y) { break; } } } } else if !x.is_control() || x == '\t' { out.push(x); }
    }
    out
}
/// The line that says why it ended: the last one with an error, or else the last one, if it `spoke` before it ended. What was ended from outside has
/// only said what it was doing, and that looked like the reason (#259).
fn reason(log: &[String], spoke: bool) -> Option<String> {
    let log: Vec<&str> = log.iter().map(|l| crate::logging::message(l)).filter(|l| !l.trim_start().starts_with("note:")).collect();
    log.iter().rev().find(|l| { let l = l.to_lowercase(); l.contains("error") || l.contains("failed") || l.contains("not enough") }).or(log.last().filter(|_| spoke)).map(|l| l.trim().to_string())
}
/// What the page shows of the log when the engine has crashed.
pub fn last_words(root: &Path) -> Vec<String> { tail(root, "engine.log", LAST) }

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn what_was_typed_and_what_was_chosen() {
        let list = |t: &str| -> Vec<(String, String)> { t.split_whitespace().map(|x| x.split_once('=').unwrap()).map(|(k, v)| (k.into(), v.into())).collect() };
        let typed = Typed { id: "a".into(), options: list("ctx=65536 draft=off gpu=1 kv=int8 simd=avx512") };
        let with = |typed: &Typed, id: &str, first: bool, chosen: &str| arguments(typed, &Start { id: id.into(), model: format!("{id}.gguf"), typed: first, ..Start::default() }, &list(chosen)).join(" ");
        // the first start is what was typed and nothing else
        assert_eq!(with(&typed, "a", true, "ctx=16384 slots=2"), "serve --model a.gguf --ctx 65536 --draft off --gpu 1 --kv int8 --simd avx512");
        // started on the page: its settings count more, the rest stays
        assert_eq!(with(&typed, "a", false, "ctx=16384 slots=2"), "serve --model a.gguf --ctx 16384 --draft off --gpu 1 --kv int8 --simd avx512 --slots 2");
        // another model gets only what is not about a model
        assert_eq!(with(&typed, "b", false, "ctx=16384"), "serve --model b.gguf --gpu 1 --simd avx512 --ctx 16384");
        // `pyroclast ui`, as ever
        assert_eq!(with(&Typed::default(), "", false, "ctx=16384 bind=0.0.0.0"), "serve --model .gguf --ctx 16384");
    }
    #[test] fn finds_the_reason() {
        let l = |s: &str| s.lines().map(bare).collect::<Vec<_>>();
        assert_eq!(bare("\x1b[1;31mred\x1b[0m and\x07 plain  "), "red and plain");
        assert_eq!(reason(&l("Pyroclast 1\n  not enough VRAM for the model: x\n  bye"), true).unwrap(), "not enough VRAM for the model: x");
        assert_eq!(reason(&l("thread 'main' panicked at src/hip.rs:85:9:\nHIP kernel launch failed: x (719)\nnote: run with `RUST_BACKTRACE=1`"), false).unwrap(), "HIP kernel launch failed: x (719)");
        assert_eq!(reason(&l("port 8083: in use\nnote: x"), true).unwrap(), "port 8083: in use");
        assert_eq!(reason(&l("Pyroclast 1 on a card | reserving 4.75"), false), None);
        assert_eq!(reason(&[], true), None);
    }
}
