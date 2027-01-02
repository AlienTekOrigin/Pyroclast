// `serve --ui --router`: starts without a model, and every request names the one it wants. Only one model fits on the card, so requests stand in
// one line, in the order they came: the first one waits until its model runs, and a model gives way only when its answers are finished.
use super::{connect, models::Found, watch, Phase, Ui};
use crate::json::{q, J};
use crate::server::{self, gone, Request};
use std::collections::VecDeque;
use std::net::TcpStream;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Requests that may wait. Each holds one of the 64 connections, which the page needs too.
const MOST: usize = 32;
/// A model that did not start is not tried again before.
const PAUSE: Duration = Duration::from_secs(60);
const LOOK: Duration = Duration::from_millis(50);

/// Locked before `own`, `scan` and the others.
#[derive(Default)]
pub struct Router { line: Mutex<Line> }
#[derive(Default)]
struct Line { next: u64, waiting: VecDeque<u64>, /// requests that the engine is answering
    busy: usize, /// counts the times that the page has stopped the model
    stops: u64, /// the model is about to rest (rest.rs): nobody gets in until that is done
    shut: bool, /// the model (its id) that did not start, when that was, and why
    failed: Option<(String, Instant, String)> }

/// A place in the line, and after `admitted` one at the engine. Whatever ends the request gives it back.
pub struct Place<'a> { router: &'a Router, id: u64, admitted: bool }
impl Drop for Place<'_> {
    fn drop(&mut self) {
        let mut l = self.router.line.lock().unwrap();
        if self.admitted { l.busy -= 1; } else { l.waiting.retain(|w| *w != self.id); }
    }
}
/// What the first in the line does next.
#[derive(Debug, PartialEq)]
enum Next { Go, Wait, Start, Fail(String) }
/// `runs`: the phase of the engine and the id of its model. `mine`: whether this request has started its model already.
fn next(want: &str, (phase, runs, why): (Phase, &str, &str), busy: usize, mine: bool, failed: Option<&str>) -> Next {
    match phase {
        Phase::Ready if runs == want => Next::Go,
        Phase::Loading => Next::Wait,
        Phase::Crashed if mine && runs == want => Next::Fail(why.into()),
        _ => match failed { Some(why) => Next::Fail(why.into()), None if busy > 0 => Next::Wait, None => Next::Start },
    }
}

impl Router {
    /// The page has stopped the model: who waits is sent away, or the next in the line would start it again at once.
    pub fn stopped(&self) { self.line.lock().unwrap().stops += 1; }

    /// For what goes to the model that runs, whichever that is.
    pub fn hold(&self) -> Place<'_> {
        loop {
            { let mut l = self.line.lock().unwrap(); if !l.shut { l.busy += 1; return Place { router: self, id: 0, admitted: true }; } }
            std::thread::sleep(LOOK);
        }
    }
    pub fn busy(&self) -> bool { let l = self.line.lock().unwrap(); l.busy > 0 || !l.waiting.is_empty() }
    /// Keeps everybody out until `reopen`. Not if somebody is there or waits.
    pub fn shut(&self) -> bool { let mut l = self.line.lock().unwrap(); l.shut = l.busy == 0 && l.waiting.is_empty(); l.shut }
    pub fn reopen(&self) { self.line.lock().unwrap().shut = false; }
    fn enter(&self) -> Option<(Place<'_>, u64)> {
        let mut l = self.line.lock().unwrap();
        if l.waiting.len() >= MOST { return None; }
        l.next += 1;
        let id = l.next;
        l.waiting.push_back(id);
        Some((Place { router: self, id, admitted: false }, l.stops))
    }
    /// Waits until the model runs and it is this request's turn. Ok(None): the client has gone.
    pub fn turn(&self, ui: &Ui, s: &TcpStream, f: &Found) -> Result<Option<Place<'_>>, String> {
        let (mut place, stops) = self.enter().ok_or("too many requests are waiting for a model")?;
        let mut mine = false;
        loop {
            if gone(s) { return Ok(None); }
            let what = {
                let mut l = self.line.lock().unwrap();
                if l.stops != stops { drop(l); return Err("the model was stopped on Pyroclast's page".into()); }
                if l.shut || l.waiting.front() != Some(&place.id) { Next::Wait } else {
                    let failed = l.failed.as_ref().filter(|x| x.0 == f.id && x.1.elapsed() < PAUSE).map(|x| x.2.clone());
                    let what = { let o = ui.own.lock().unwrap(); next(&f.id, (o.phase, &o.what.id, &o.why), l.busy, mine, failed.as_deref()) };
                    if what == Next::Go { l.waiting.pop_front(); l.busy += 1; place.admitted = true; }
                    what
                }
            };
            match what {
                Next::Go => return Ok(Some(place)),
                Next::Wait => std::thread::sleep(LOOK),
                // only the first in the line comes here, so nobody starts another one meanwhile
                Next::Start => { mine = true; if let Err(why) = ui.wake(f) { return Err(self.failed(f, why)); } }
                Next::Fail(why) => return Err(if mine { self.failed(f, why) } else { why }),
            }
        }
    }
    fn failed(&self, f: &Found, why: String) -> String {
        let why = format!("{} did not start: {why}", f.name);
        self.line.lock().unwrap().failed = Some((f.id.clone(), Instant::now(), why.clone()));
        why
    }
}

/// The model of this name: as the server reports it, or the short one that --model knows. Of several files with one name the first counts, as on the page.
fn named<'a>(list: &'a [Found], name: &str) -> Option<&'a Found> { list.iter().filter(|f| f.verdict.ok).find(|f| f.name == name || f.known == Some(name)) }
/// The same, but while Pyroclast still looks for models an unknown one may turn up.
fn find(ui: &Ui, s: &TcpStream, name: &str) -> Option<Found> {
    loop {
        { let scan = ui.scan.lock().unwrap(); if let Some(f) = named(&scan.list, name) { return Some(f.clone()); } if !scan.busy { return None; } }
        if gone(s) { return None; }
        std::thread::sleep(LOOK);
    }
}
/// The model that a request names in its body. Err: what is wrong with it.
pub fn wanted(ui: &Ui, s: &TcpStream, body: &[u8]) -> Result<Found, String> {
    let b = std::str::from_utf8(body).map_err(|e| e.to_string()).and_then(J::parse)?;
    let name = b.get("model").and_then(J::str).filter(|n| !n.is_empty()).ok_or("name a model in \"model\": /v1/models lists them")?;
    find(ui, s, name).ok_or_else(|| format!("there is no model '{name}' here: /v1/models lists those there are"))
}

fn describe(ui: &Ui, f: &Found) -> String {
    let status = { let o = ui.own.lock().unwrap(); match o.phase { Phase::Ready if o.what.id == f.id => "loaded", Phase::Loading if o.what.id == f.id => "loading", _ => "unloaded" } };
    // how long a chat can get is known only once the model has run
    let ctx = connect::context(ui, f).map_or(String::new(), |c| format!("\"context_length\":{c},\"max_model_len\":{c},\"meta\":{{\"n_ctx\":{c}}},"));
    format!("{{\"id\":{},\"object\":\"model\",\"created\":0,\"owned_by\":\"pyroclast\",{ctx}\"architecture\":{{\"input_modalities\":{},\"output_modalities\":[\"text\"]}},\"status\":{{\"value\":\"{status}\"}}}}", q(&f.name), if f.pictures { "[\"text\",\"image\"]" } else { "[\"text\"]" })
}
/// What the router answers without an engine. None: that is for the engine. `path`: without /v1. `open`: whether the network can reach us.
pub fn answer(ui: &Ui, s: &TcpStream, rq: &Request, path: &str, open: bool) -> Option<(u16, String)> {
    if rq.method == "OPTIONS" { return Some((204, String::new())); }
    if writes(rq, path) { return None; }
    let get = rq.method == "GET";
    if get && path == "/models" {
        while { let scan = ui.scan.lock().unwrap(); scan.busy && scan.list.is_empty() } { if gone(s) { break; } std::thread::sleep(LOOK); }
        let mut list: Vec<Found> = vec![];
        for f in ui.scan.lock().unwrap().list.iter().filter(|f| f.verdict.ok) { if !list.iter().any(|x| x.name == f.name) { list.push(f.clone()); } }
        return Some((200, format!("{{\"object\":\"list\",\"data\":[{}]}}", list.iter().map(|f| describe(ui, f)).collect::<Vec<_>>().join(","))));
    }
    if let Some(name) = path.strip_prefix("/models/").filter(|_| get) {
        return Some(find(ui, s, name).map_or_else(|| (404, server::fail("not_found", "there is no such model")), |f| (200, describe(ui, &f))));
    }
    let (phase, runs) = { let o = ui.own.lock().unwrap(); (o.phase, o.what.name.clone()) };
    // the router is there, whatever its models do; a model that runs says more about itself
    if get && path == "/health" && phase != Phase::Ready { return Some((200, format!("{{\"status\":\"ok\",\"engine\":\"pyroclast\",\"version\":\"{}\",\"model\":\"\",\"lan\":{open}}}", crate::VERSION))); }
    // nothing else loads a model, and one that is just ending is not asked any more
    if !matches!(phase, Phase::Loading | Phase::Ready) { return Some((503, server::fail("unavailable_error", "no model is loaded: a request for an answer loads the one it names"))); }
    // questions about another model than the one that runs do not load it
    let asked = rq.query.split('&').find_map(|x| x.strip_prefix("model="))?;
    let same = named(&ui.scan.lock().unwrap().list, asked).is_some_and(|f| f.name == runs);
    (!same).then(|| (503, server::fail("unavailable_error", "this model is not loaded")))
}
/// Whether a request makes the engine write, so that its model has to be loaded.
pub fn writes(rq: &Request, path: &str) -> bool { rq.method == "POST" && matches!(path, "/chat/completions" | "/responses") }
/// The engine, once it is this request's turn. Err: what to answer instead, None if nobody waits for an answer any more.
pub fn engine<'a>(ui: &'a Ui, r: &'a Router, s: &TcpStream, body: &[u8]) -> Result<(TcpStream, Place<'a>), Option<(u16, String)>> {
    let f = wanted(ui, s, body).map_err(|why| Some((400, why)))?;
    let place = r.turn(ui, s, &f).map_err(|why| Some((503, why)))?.ok_or(None)?;
    let e = watch::connect(ui.engine[0]).ok_or_else(|| Some((503, "the model has stopped with an error".to_string())))?;
    Ok((e, place))
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{accept, models::{Kind, Verdict}, tests::bare, Do, Door, Own, Scan, Served};
    use std::io::{BufReader, Read, Write};
    use std::net::TcpListener;
    use std::sync::{mpsc::channel, Arc};
    use std::thread::{sleep, spawn};

    #[test] fn who_goes_next() {
        let n = |phase, runs, busy, mine, failed| next("a", (phase, runs, "why"), busy, mine, failed);
        assert_eq!(n(Phase::None, "", 0, false, None), Next::Start);
        assert_eq!(n(Phase::Ready, "a", 3, false, None), Next::Go);
        assert_eq!((n(Phase::Ready, "b", 1, false, None), n(Phase::Ready, "b", 0, false, None)), (Next::Wait, Next::Start));
        assert_eq!((n(Phase::Loading, "a", 0, true, None), n(Phase::Loading, "b", 0, false, None)), (Next::Wait, Next::Wait));
        assert_eq!(n(Phase::Crashed, "a", 0, true, None), Next::Fail("why".into())); // it did not start
        assert_eq!(n(Phase::Crashed, "a", 0, false, None), Next::Start); // it ended some time after it had started
        assert_eq!(n(Phase::Crashed, "a", 0, false, Some("x")), Next::Fail("x".into()));
        assert_eq!(n(Phase::Ready, "b", 1, false, Some("x")), Next::Fail("x".into())); // the other one need not give way for it
    }
    #[test] fn the_line_is_not_endless_and_forgets_who_left() {
        let r = Router::default();
        let mut all: Vec<_> = (0..MOST).map(|_| r.enter().unwrap().0).collect();
        assert!(r.enter().is_none());
        let first = all.remove(0).id;
        assert!(r.enter().is_some() && r.line.lock().unwrap().waiting.front() == Some(&(first + 1)));
        drop(all);
        { let _a = r.hold(); assert_eq!(r.line.lock().unwrap().busy, 1); }
        assert!(r.line.lock().unwrap().waiting.is_empty() && r.line.lock().unwrap().busy == 0);
    }

    fn found(name: &str, ok: bool) -> Found {
        let verdict = Verdict { kind: Kind::Muse, ok, why: "no".into(), detail: String::new() };
        Found { id: format!("id-{name}"), file: format!("{name}.gguf").into(), parts: vec![], name: name.into(), title: name.into(), quant: String::new(), bits: None, bytes: 1, known: (name == "a").then_some("short"), loras: vec![], pictures: false, verdict }
    }
    /// A router with the models a, b, one that does not start and one that cannot run, before an engine that takes 300 ms for an answer.
    struct World { ui: Arc<Ui>, port: u16, starts: Arc<Mutex<Vec<String>>> }
    impl World {
        fn new(key: Option<&str>) -> World { World::with(key, Some(Router::default()), None) }
        fn with(key: Option<&str>, router: Option<Router>, rest: Option<super::super::rest::Rest>) -> World {
            let (engine, listen) = (TcpListener::bind("127.0.0.1:0").unwrap(), TcpListener::bind("127.0.0.1:0").unwrap());
            let (inner, port) = (engine.local_addr().unwrap().port(), listen.local_addr().unwrap().port());
            let (tx, todo) = channel();
            let key = key.map(|k| crate::key::Key::new(k.into()).unwrap());
            let list = vec![found("a", true), found("b", true), found("broken", true), found("other", false)];
            let served = Served::new(vec![], None, &[port], false);
            let ui = Arc::new(Ui { keeper: Mutex::new(tx), scan: Mutex::new(Scan { list, ..Scan::default() }), router, rest, ..bare(Door::Served(served), inner, key) });
            let starts = Arc::new(Mutex::new(vec![]));
            let (u, log) = (ui.clone(), starts.clone());
            spawn(move || for d in todo {
                match d {
                    Do::Start(what, tell) => {
                        log.lock().unwrap().push(what.name.clone());
                        let (broken, serial) = (what.name == "broken", u.own.lock().unwrap().serial + 1);
                        *u.own.lock().unwrap() = Own { phase: Phase::Loading, what: *what, serial, ..Own::default() };
                        let _ = tell.send(Ok(()));
                        let u = u.clone();
                        spawn(move || { sleep(Duration::from_millis(200)); let mut o = u.own.lock().unwrap(); if o.serial == serial && o.phase == Phase::Loading { (o.phase, o.why) = if broken { (Phase::Crashed, "no room".into()) } else { (Phase::Ready, String::new()) }; } });
                    }
                    Do::Key(..) => {}
                    Do::Stop(tell) => { u.own.lock().unwrap().phase = Phase::None; let _ = tell.send(Ok(())); }
                }
            });
            let u = ui.clone();
            spawn(move || for s in engine.incoming() {
                let (mut s, u) = (s.unwrap(), u.clone());
                spawn(move || {
                    server::read_request(&mut BufReader::new(crate::ui::pc::twin(&s).unwrap())).unwrap().unwrap();
                    let now = || { let o = u.own.lock().unwrap(); (o.what.name.clone(), o.serial) };
                    let before = now();
                    sleep(Duration::from_millis(300));
                    let b = if now() == before { format!("ENGINE {}", before.0) } else { "CUT OFF".into() };
                    let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{b}", b.len());
                });
            });
            let u = ui.clone();
            spawn(move || accept(&u, listen));
            World { ui, port, starts }
        }
        fn send(&self, method: &str, path: &str, more: &str, body: &str) -> TcpStream {
            let mut s = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
            write!(s, "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n{more}Connection: close\r\nContent-Length: {}\r\n\r\n{body}", self.port, body.len()).unwrap();
            s
        }
        fn ask(&self, method: &str, path: &str, more: &str, body: &str) -> (u16, String) { read(self.send(method, path, more, body)) }
        fn chat(&self, model: &str) -> TcpStream { let s = self.send("POST", "/v1/chat/completions", "", &format!("{{\"model\":\"{model}\"}}")); sleep(Duration::from_millis(30)); s }
        fn started(&self) -> String { self.starts.lock().unwrap().join(" ") }
    }
    fn read(mut s: TcpStream) -> (u16, String) { let mut t = String::new(); s.read_to_string(&mut t).unwrap(); (t[9..12].parse().unwrap(), t) }

    #[test] fn loads_what_is_asked_for_and_cuts_nobody_off() {
        let w = World::new(None);
        // two at once start it once; b waits until both are done; a after b comes after b
        let all: Vec<_> = ["a", "short", "b", "a"].iter().map(|m| w.chat(m)).collect();
        for (s, m) in all.into_iter().zip(["a", "a", "b", "a"]) { let (code, t) = read(s); assert!(code == 200 && t.contains(&format!("ENGINE {m}")), "{t}"); }
        assert_eq!(w.started(), "a b a");
        // the page's own chat stands in the same line
        let origin = format!("Origin: http://127.0.0.1:{}\r\n", w.port);
        assert!(w.ask("POST", "/api/chat", &origin, "{\"model\":\"b\"}").1.contains("ENGINE b"));
        assert_eq!(w.started(), "a b a b");
        let l = w.ui.router.as_ref().unwrap().line.lock().unwrap();
        assert!(l.waiting.is_empty() && l.busy == 0);
    }
    #[test] fn a_model_rests_and_comes_back() {
        let after = Duration::from_millis(500);
        for router in [None, Some(Router::default())] {
            let alone = router.is_none();
            let w = World::with(None, router, Some(super::super::rest::Rest::new(after)));
            let u = w.ui.clone();
            spawn(move || super::super::rest::run(&u));
            let phase = || w.ui.own.lock().unwrap().phase;
            let first = w.ui.scan.lock().unwrap().list[0].clone();
            w.ui.start(&first, None).unwrap();
            sleep(Duration::from_millis(250));
            // answers one after another for longer than it waits: none is cut off, and it is not started again
            for _ in 0..3 { let (code, t) = read(w.chat("a")); assert!(code == 200 && t.contains("ENGINE a"), "{t}"); }
            assert_eq!((w.started().as_str(), phase() == Phase::Ready), ("a", true));
            sleep(after * 2);
            assert!(phase() == Phase::None && w.ui.rest.as_ref().unwrap().asleep().unwrap().name == "a");
            // nobody takes it for gone, and only a request for an answer wakes it
            assert_eq!((w.ask("GET", "/health", "", "").0, w.ask("GET", "/v1/models", "", "").0, w.ask("GET", "/metrics", "", "").0), (200, 200, 503));
            if alone { assert!(w.ask("GET", "/health", "", "").1.contains("\"asleep\":true")); }
            assert_eq!(w.started(), "a");
            let all: Vec<_> = (0..2).map(|_| w.chat("a")).collect();
            for s in all { let (code, t) = read(s); assert!(code == 200 && t.contains("ENGINE a"), "{t}"); }
            assert_eq!(w.started(), "a a");
            // stopped by hand it stays stopped
            w.ui.stop().unwrap();
            assert!(w.ui.rest.as_ref().unwrap().asleep().is_none());
            if alone { read(w.chat("a")); assert_eq!(w.started(), "a a"); }
        }
    }
    #[test] fn only_a_request_for_an_answer_loads_a_model() {
        let w = World::new(Some("the-key"));
        let key = "Authorization: Bearer the-key\r\n";
        assert_eq!(w.ask("POST", "/v1/chat/completions", "", "{\"model\":\"a\"}").0, 401);
        assert_eq!(w.ask("POST", "/v1/chat/completions", &format!("{key}Origin: https://evil.example\r\n"), "{\"model\":\"a\"}").0, 403);
        for b in ["{}", "", "x", "{\"model\":\"\"}", "{\"model\":\"nobody\"}", "{\"model\":\"other\"}", "{\"model\":7}"] { assert_eq!(w.ask("POST", "/v1/chat/completions", key, b).0, 400, "{b}"); }
        let (code, t) = w.ask("GET", "/v1/models", key, "");
        assert!(code == 200 && t.contains("\"id\":\"a\"") && t.contains("\"id\":\"b\"") && t.contains("unloaded") && !t.contains("other") && !t.contains("gguf"), "{t}");
        assert_eq!((w.ask("GET", "/models/b", key, "").0, w.ask("GET", "/models/x", key, "").0), (200, 404));
        assert_eq!((w.ask("GET", "/health", "", "").0, w.ask("OPTIONS", "/v1/chat/completions", "", "").0), (200, 204));
        for p in ["/props", "/v1/stats", "/metrics", "/props?model=a"] { assert_eq!(w.ask("GET", p, key, "").0, 503, "{p}"); }
        assert_eq!(w.ask("POST", "/slots/0?action=save", key, "{}").0, 503);
        assert_eq!(w.started(), "");
        assert!(w.ask("POST", "/v1/responses", key, "{\"model\":\"a\"}").1.contains("ENGINE a"));
        assert!(w.ask("GET", "/v1/models", key, "").1.contains("\"value\":\"loaded\""));
        assert_eq!((w.ask("GET", "/props?model=a", key, "").0, w.ask("GET", "/props?model=b", key, "").0), (200, 503));
        assert_eq!(w.started(), "a");
    }
    #[test] fn a_model_that_does_not_start_holds_nobody_up() {
        let w = World::new(None);
        let all: Vec<_> = ["broken", "broken", "a"].iter().map(|m| w.chat(m)).collect();
        let all: Vec<_> = all.into_iter().map(read).collect();
        assert!(all[0].0 == 503 && all[0].1.contains("no room") && all[1].0 == 503 && all[1].1.contains("no room") && all[2].1.contains("ENGINE a"), "{all:?}");
        assert_eq!(w.started(), "broken a");
        assert_eq!((read(w.chat("broken")).0, w.started().as_str()), (503, "broken a")); // not again so soon, and a stays
    }
    #[test] fn who_leaves_or_is_stopped_gives_his_place_back() {
        let w = World::new(None);
        let (a, gone) = (w.chat("a"), w.chat("b"));
        drop(gone);
        assert!(read(a).1.contains("ENGINE a"));
        assert!(read(w.chat("a")).1.contains("ENGINE a"));
        assert_eq!(w.started(), "a");
        // Stop on the page sends away who waits, and the next request loads the model again
        let b = w.chat("b");
        w.ui.stop().unwrap();
        assert!(read(b).1.contains("was stopped"));
        assert!(read(w.chat("a")).1.contains("ENGINE a"));
        let l = w.ui.router.as_ref().unwrap().line.lock().unwrap();
        assert!(l.waiting.is_empty() && l.busy == 0);
    }
    #[test] fn options_of_one_model_are_refused() {
        let of = |t: &str| super::super::alone(&crate::Args::parse(t.split(' ').map(String::from)).unwrap());
        assert!(of("serve --ui --router --port 1 --gpu 1 --api-key x --models .").is_ok());
        assert!(of("serve --ui --router --model qwen4").unwrap_err().contains("--model"));
        assert!(of("serve --ui --router --ctx 4096").unwrap_err().contains("--ctx"));
    }
}
