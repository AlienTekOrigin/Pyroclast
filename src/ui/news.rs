// New versions. Once a day, while the page is open, GitHub is asked for its list of releases; the page then shows what is new and can install it. The
// question carries nothing about the user or this PC. Downloading and replacing the program is the work of manage.rs, for `pyroclast update` too.
use super::{fetch, hub, watch, Phase, Ui};
use crate::json::{q, J};
use crate::manage::{self, version_cmp, Way};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const DAY: u64 = 86_400;
/// How long "in a week" is.
const LATER: u64 = 7 * DAY;
/// After a question that failed, the next one comes in an hour.
const SOON: u64 = 3600;

/// `bytes`: the size of the download for this system, 0 if there is none.
#[derive(Clone, Debug, Default, PartialEq)]
struct Release { version: String, date: String, notes: String, bytes: u64 }

/// What the user has chosen, in ui.json. `later`: no word about it until then, in seconds since 1970.
#[derive(Clone, Default, PartialEq)]
pub struct Choice { off: bool, skip: String, later: u64 }
impl Choice {
    pub fn load(j: &J) -> Choice {
        Choice { off: j.get("news").and_then(J::str) == Some("off"), skip: j.get("news_skip").and_then(J::str).unwrap_or("").into(), later: j.get("news_later").and_then(J::num).map_or(0, |n| n as u64) }
    }
    pub fn json(&self) -> String { format!("\"news\": \"{}\",\n  \"news_skip\": {},\n  \"news_later\": {}", if self.off { "off" } else { "on" }, q(&self.skip), self.later) }
    fn silent(&self, version: &str, now: u64) -> bool { self.off || self.skip == version || now < self.later }
}

/// `asked`: when GitHub answered last. `before`: the version that an update has replaced. Both and the list are kept in news.json.
/// `work`: what is being done, empty if nothing.
#[derive(Default)]
struct Known { asked: u64, list: Vec<Release>, before: String, work: &'static str, failed: String }
#[derive(Default)]
pub struct News(Mutex<Known>);

fn now() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs()) }

/// GitHub's answer. Drafts, previews and what has no plain version number are left out, and of the notes the part about installing.
fn read(text: &str) -> Result<Vec<Release>, String> {
    let Ok(J::Arr(all)) = J::parse(text) else { return Err("GitHub's answer could not be read.".into()) };
    let set = |r: &J, k: &str| r.get(k).is_some_and(J::is_true);
    let mut list: Vec<Release> = all.iter().filter(|r| !set(r, "draft") && !set(r, "prerelease")).filter_map(|r| {
        let s = |k: &str| r.get(k).and_then(J::str).unwrap_or("");
        let version = s("tag_name").trim_start_matches('v');
        if version.is_empty() || !version.bytes().all(|b| b.is_ascii_digit() || b == b'.') { return None; }
        let notes = s("body").replace("\r\n", "\n");
        let bytes = r.get("assets").map_or(0, |a| a.arr().iter().find(|a| a.get("name").and_then(J::str) == Some(manage::ASSET)).and_then(|a| a.get("size").and_then(J::num)).map_or(0, |n| n as u64));
        Some(Release { version: version.into(), date: s("published_at").chars().take(10).collect(), notes: notes.split("\n## Install").next().unwrap_or("").trim().into(), bytes })
    }).collect();
    list.sort_by(|a, b| version_cmp(&b.version, &a.version));
    Ok(list)
}
/// Those after `current`, the newest first.
fn newer<'a>(list: &'a [Release], current: &str) -> Vec<&'a Release> { list.iter().filter(|r| version_cmp(&r.version, current).is_gt()).collect() }

impl Known {
    fn load(root: &Path) -> Known {
        let j = std::fs::read_to_string(root.join("news.json")).ok().and_then(|t| J::parse(&t).ok()).unwrap_or(J::Null);
        let s = |j: &J, k: &str| j.get(k).and_then(J::str).unwrap_or("").to_string();
        let n = |j: &J, k: &str| j.get(k).and_then(J::num).map_or(0, |n| n as u64);
        let list = j.get("list").map_or(vec![], |l| l.arr().iter().map(|r| Release { version: s(r, "version"), date: s(r, "date"), notes: s(r, "notes"), bytes: n(r, "bytes") }).collect());
        Known { asked: n(&j, "asked").min(now()), list, before: s(&j, "before"), ..Known::default() }
    }
    fn save(&self, root: &Path) {
        let list: Vec<String> = self.list.iter().map(|r| r.json()).collect();
        let _ = super::settings::replace_private(&root.join("news.json"), &format!("{{\"asked\":{},\"before\":{},\"list\":[{}]}}", self.asked, q(&self.before), list.join(",")));
    }
}
impl Release { fn json(&self) -> String { format!("{{\"version\":{},\"date\":{},\"notes\":{},\"bytes\":{}}}", q(&self.version), q(&self.date), q(&self.notes), self.bytes) } }

impl News {
    pub fn load(root: &Path) -> News { News(Mutex::new(Known::load(root))) }
    /// The version that the line in the menu names, if it should.
    pub fn told(&self, c: &Choice) -> Option<String> {
        let k = self.0.lock().unwrap();
        newer(&k.list, crate::VERSION).first().map(|r| r.version.clone()).filter(|v| k.work.is_empty() && !c.silent(v, now()))
    }
    fn ask(&self, root: &Path) -> Result<(), String> {
        let r = fetch::unnamed(&manage::releases_url()).map_err(|e| {
            // its reasons speak of models
            if e.starts_with("There is no connection to ") { "There is no connection to GitHub.".into() } else if e.starts_with("The site wants a login") { "GitHub asks for a pause. Try again in an hour.".into() } else { e.replace(&hub::host(), "GitHub") }
        }).and_then(|t| read(&t));
        let mut k = self.0.lock().unwrap();
        match r {
            Ok(list) => { (k.list, k.asked) = (list, now()); k.save(root); Ok(()) }
            Err(e) => { k.asked = now().saturating_sub(DAY - SOON); Err(e) }
        }
    }
}

/// Asks once a day, but never while nobody has the page open, nor if the user does not want it.
pub fn run(ui: &Ui) {
    loop {
        std::thread::sleep(Duration::from_secs(10));
        if !ui.kept.lock().unwrap().news.off && watch::open(ui) && now().saturating_sub(ui.news.0.lock().unwrap().asked) >= DAY { let _ = ui.news.ask(&ui.root); }
    }
}

/// Who may replace the program: only the page of `pyroclast ui`, which belongs to one PC and its user, and only what the installer put there.
fn way(ui: &Ui) -> Way { match manage::way() { Way::Button if ui.served() => Way::Command("pyroclast update; pyroclast restart"), w => w } }

pub fn json(ui: &Ui) -> String {
    let c = ui.kept.lock().unwrap().news.clone();
    let k = ui.news.0.lock().unwrap();
    let new = newer(&k.list, crate::VERSION);
    let (button, command, words) = match way(ui) { Way::Button => (true, "", ""), Way::Command(c) => (false, c, ""), Way::Words(w) => (false, "", w) };
    let bytes = new.first().map_or(0, |r| r.bytes);
    let part = if k.work == LOADING && bytes > 0 { format!("{:.3}", (manage::arrived() as f64 / bytes as f64).min(1.0)) } else { "null".into() };
    let back = button && !k.before.is_empty() && manage::has_previous();
    format!("{{\"on\":{},\"current\":{},\"latest\":{},\"silent\":{},\"asked\":{},\"list\":[{}],\"button\":{button},\"command\":{},\"words\":{},\"work\":{},\"part\":{part},\"failed\":{},\"before\":{}}}", !c.off, q(crate::VERSION),
        new.first().map_or("null".into(), |r| q(&r.version)), new.first().is_some_and(|r| c.silent(&r.version, now())), if k.asked == 0 || k.list.is_empty() { "null".into() } else { now().saturating_sub(k.asked).to_string() },
        new.iter().map(|r| r.json()).collect::<Vec<_>>().join(","), q(command), q(words), q(k.work), q(&k.failed), if back { q(&k.before) } else { "null".into() })
}

/// {"on": true|false}, {"skip": "0.8.1"}, {"later": true} or {"ask": true}
pub fn choose(ui: &Ui, b: &J) -> Result<(), String> {
    if b.get("ask").is_some_and(J::is_true) { return ui.news.ask(&ui.root); }
    if let Some(J::Bool(on)) = b.get("on") { ui.remember(|k| k.news = Choice { off: !on, ..Choice::default() }); }
    else if let Some(v) = b.get("skip").and_then(J::str) { ui.remember(|k| k.news.skip = v.into()); }
    else if b.get("later").is_some_and(J::is_true) { ui.remember(|k| k.news.later = now() + LATER); }
    else { return Err("This request says nothing.".into()); }
    Ok(())
}

const LOADING: &str = "Downloading";
const SWAPPING: &str = "Going back";
const STARTING: &str = "Starting again";

/// Installs the version that the page has shown, or with `back` the one before, and starts the page anew with it. Returns at once; `json` tells how it goes.
pub fn install(ui: &Arc<Ui>, b: &J) -> Result<(), String> {
    let back = b.get("back").is_some_and(J::is_true);
    if !matches!(way(ui), Way::Button) { return Err("This Pyroclast cannot be updated from the page.".into()); }
    if ui.jobs.busy() { return Err("Pause the downloads of models first.".into()); }
    let version = {
        let mut k = ui.news.0.lock().unwrap();
        if !k.work.is_empty() { return Err("An update is under way already.".into()); }
        let version = if back { k.before.clone() } else { newer(&k.list, crate::VERSION).first().map_or(String::new(), |r| r.version.clone()) };
        // the page names what it has shown: another version may have come out meanwhile
        if version.is_empty() || b.get("version").and_then(J::str) != Some(&version) { return Err("The list of versions has changed. Look at it again.".into()); }
        (k.work, k.failed) = (if back { SWAPPING } else { LOADING }, String::new());
        version
    };
    let u = ui.clone();
    let work = move || {
        let done = if back { manage::install_previous(&version) } else { manage::install_release(&version) };
        if let Err(e) = done { let mut k = u.news.0.lock().unwrap(); (k.work, k.failed) = ("", e); return; }
        { let mut k = u.news.0.lock().unwrap(); (k.work, k.before) = (STARTING, crate::VERSION.into()); k.save(&u.root); }
        // who goes back does not want to hear of the same version at once
        u.remember(|k| k.news.skip = if back { crate::VERSION.into() } else { String::new() });
        std::thread::sleep(Duration::from_millis(1200)); // so that the page hears of it
        if let Err(e) = leave(&u) { let mut k = u.news.0.lock().unwrap(); (k.work, k.failed) = ("", e); }
    };
    super::go("update", work).inspect_err(|_| ui.news.0.lock().unwrap().work = "")
}
/// Ends the model and the page's own loop; `super::run` then starts the new program, which starts the model again.
fn leave(ui: &Ui) -> Result<(), String> {
    let id = { let o = ui.own.lock().unwrap(); if matches!(o.phase, Phase::Loading | Phase::Ready) { o.what.id.clone() } else { String::new() } };
    if !id.is_empty() { ui.stop()?; }
    ui.close(id);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    const ANSWER: &str = r###"[
        {"tag_name":"v0.9.0","draft":true,"prerelease":false,"body":"not out","published_at":"2027-02-01T00:00:00Z","assets":[]},
        {"tag_name":"v0.10.1","draft":false,"prerelease":false,"body":"**New**\r\n- a <b>word</b>\r\n\r\n## Install\r\n\r\nirm x | iex","published_at":"2027-03-01T10:00:00Z","assets":[{"name":"pyroclast-linux-x64.tar.gz","size":5},{"name":"pyroclast-windows-x64.zip","size":5}]},
        {"tag_name":"v0.9.2","draft":false,"prerelease":false,"body":"Fixes","published_at":"2027-02-03T10:00:00Z","assets":[]},
        {"tag_name":"nightly","draft":false,"prerelease":false,"body":"x"},
        {"tag_name":"v0.9.3","draft":false,"prerelease":true,"body":"x"}]"###;

    #[test] fn reads_the_list_of_releases() {
        let l = read(ANSWER).unwrap();
        assert_eq!(l.iter().map(|r| r.version.as_str()).collect::<Vec<_>>(), ["0.10.1", "0.9.2"]);
        assert_eq!(l[0], Release { version: "0.10.1".into(), date: "2027-03-01".into(), notes: "**New**\n- a <b>word</b>".into(), bytes: 5 });
        let after = |v: &str| newer(&l, v).len();
        assert_eq!((after("0.8.0"), after("0.9.2"), after("0.10.1"), after("0.11.0")), (2, 1, 0, 0));
        assert!(read("{\"message\":\"API rate limit exceeded\"}").is_err() && read("<html>").is_err() && read("[]").unwrap().is_empty());
    }
    #[test] fn keeps_what_it_knows() {
        let d = std::env::temp_dir().join(format!("pyroclast-news-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let k = Known { asked: 7, list: read(ANSWER).unwrap(), before: "0.8.0".into(), ..Known::default() };
        k.save(&d);
        let back = Known::load(&d);
        assert_eq!((back.asked, &back.list, back.before.as_str()), (7, &k.list, "0.8.0"));
        let _ = std::fs::remove_dir_all(&d);
        assert!(Known::load(&d).list.is_empty());
    }
    #[test] fn says_nothing_when_asked_to() {
        let c = |t: &str| Choice::load(&J::parse(t).unwrap());
        assert!(!c("{}").silent("0.8.1", 100)); // on from the start
        assert!(c(r#"{"news":"off"}"#).silent("0.8.1", 100));
        assert!(c(r#"{"news_skip":"0.8.1"}"#).silent("0.8.1", 100) && !c(r#"{"news_skip":"0.8.1"}"#).silent("0.8.2", 100));
        assert!(c(r#"{"news_later":101}"#).silent("0.8.1", 100) && !c(r#"{"news_later":100}"#).silent("0.8.1", 100));
        let all = Choice { off: true, skip: "0.8.1".into(), later: 12 };
        assert!(c(&format!("{{{}}}", all.json())) == all);
    }
}
