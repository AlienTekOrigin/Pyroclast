// `serve --ui --unload-after MINUTES`: a model that nobody has used for so long gives the card and the RAM back. The next request for an answer loads
// it again, exactly as it was started. Requests stand in the router's line, so that none comes in between.
use super::{router::{Place, Router}, watch, Do, Phase, Start, Ui};
use crate::json::q;
use crate::logging;
use crate::server::{self, gone, Request};
use std::net::TcpStream;
use std::sync::Mutex;
use std::time::{Duration, Instant};

pub struct Rest { after: Duration, /// without --router
    line: Router, since: Mutex<Instant>, /// what was running, as it was started
    asleep: Mutex<Option<Start>> }
impl Rest {
    pub fn new(after: Duration) -> Rest { Rest { after, line: Router::default(), since: Mutex::new(Instant::now()), asleep: Mutex::default() } }
    /// The model that the next request loads again.
    pub fn asleep(&self) -> Option<Start> { self.asleep.lock().unwrap().clone() }
    /// Somebody has stopped it or started another one: that counts.
    pub fn forget(&self) { *self.asleep.lock().unwrap() = None; }
}
/// The line that requests stand in, if there is one.
pub fn line(ui: &Ui) -> Option<&Router> { ui.router.as_ref().or(ui.rest.as_ref().map(|r| &r.line)) }

/// Ends the model when its time has come, never during an answer.
pub fn run(ui: &Ui) {
    let (Some(r), Some(line)) = (&ui.rest, line(ui)) else { return };
    loop {
        std::thread::sleep((r.after / 10).clamp(Duration::from_millis(20), Duration::from_secs(1)));
        let runs = { let o = ui.own.lock().unwrap(); (o.phase == Phase::Ready).then(|| o.what.clone()) };
        let used = line.busy() || !ui.seen.lock().unwrap().quiet();
        let Some(what) = runs.filter(|_| !used) else { *r.since.lock().unwrap() = Instant::now(); continue };
        if r.since.lock().unwrap().elapsed() < r.after || !line.shut() { continue; }
        let name = what.name.clone();
        *r.asleep.lock().unwrap() = Some(what);
        if ui.tell(Do::Stop).is_ok() { logging::info(format!("{name} is unloaded: no request for {:.0} minutes. The next one loads it again", r.after.as_secs_f64() / 60.0)); } else { r.forget(); }
        line.reopen();
    }
}

/// The engine for a request that wants an answer, without --router. None: this is not about resting, so everything goes its usual way.
pub fn engine<'a>(ui: &'a Ui, s: &TcpStream) -> Option<Result<(TcpStream, Place<'a>), Option<(u16, String)>>> {
    let r = ui.rest.as_ref().filter(|_| ui.router.is_none())?;
    let id = match r.asleep() { Some(s) => s.id, None => { let o = ui.own.lock().unwrap(); matches!(o.phase, Phase::Loading | Phase::Ready).then(|| o.what.id.clone())? } };
    while ui.scan.lock().unwrap().busy { if gone(s) { return Some(Err(None)); } std::thread::sleep(Duration::from_millis(50)); }
    let f = ui.scan.lock().unwrap().list.iter().find(|f| f.id == id).cloned()?;
    Some(match r.line.turn(ui, s, &f) {
        Err(why) => Err(Some((503, why))),
        Ok(None) => Err(None),
        Ok(Some(place)) => watch::connect(ui.engine[0]).map(|e| (e, place)).ok_or_else(|| Some((503, "the model has stopped with an error".into()))),
    })
}
/// What is answered while the model rests: nobody should take it for gone. `path`: without /v1.
pub fn answer(ui: &Ui, rq: &Request, path: &str, open: bool) -> Option<(u16, String)> {
    let name = q(&ui.rest.as_ref().filter(|_| ui.router.is_none())?.asleep()?.name);
    if super::router::writes(rq, path) { return None; }
    Some(match (rq.method.as_str(), path) {
        ("OPTIONS", _) => (204, String::new()),
        ("GET", "/health") => (200, format!("{{\"status\":\"ok\",\"engine\":\"pyroclast\",\"version\":\"{}\",\"model\":{name},\"asleep\":true,\"lan\":{open}}}", crate::VERSION)),
        ("GET", "/models") => (200, format!("{{\"object\":\"list\",\"data\":[{{\"id\":{name},\"object\":\"model\",\"created\":0,\"owned_by\":\"pyroclast\",\"status\":{{\"value\":\"unloaded\"}}}}]}}")),
        _ => (503, server::fail("unavailable_error", "the model rests: a request for an answer loads it again")),
    })
}