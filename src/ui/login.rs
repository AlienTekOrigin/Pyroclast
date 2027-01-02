// Who has logged in to the page of `serve --ui`, if there is a key (key.rs). The key is asked for once; after that a cookie stands for it, a random word
// that is worth nothing elsewhere. The words are only in memory: when this program ends, everybody has to log in again.
use super::{reply, reply_with};
use crate::json::{q, J};
use crate::key::{same, Key};
use crate::server::{Request, WRONG};
use std::hash::{BuildHasher, Hasher, RandomState};
use std::net::TcpStream;
use std::sync::Mutex;
use std::time::{Duration, Instant};

const LASTS: Duration = Duration::from_secs(30 * 24 * 3600);
const MOST: usize = 200; // logins; the oldest gives way
const LONGEST: usize = 64 << 10; // of what is sent to log in

pub struct Login { cookie: String, list: Mutex<Vec<(String, Instant)>> }
impl Login {
    /// `port`: browsers send a cookie to every port of a PC, so two of these programs need two names.
    pub fn new(port: u16) -> Login { Login { cookie: format!("pyroclast-{port}"), list: Mutex::default() } }
    fn word<'a>(&self, cookies: &'a str) -> Option<&'a str> { cookies.split(';').filter_map(|c| c.trim().split_once('=')).find(|c| c.0 == self.cookie).map(|c| c.1) }
    fn inside(&self, cookies: &str) -> bool {
        let Some(w) = self.word(cookies) else { return false };
        self.list.lock().unwrap().iter().any(|(x, since)| same(x, w) && since.elapsed() < LASTS)
    }
    fn enter(&self) -> String {
        let new = random();
        let mut l = self.list.lock().unwrap();
        l.retain(|x| x.1.elapsed() < LASTS);
        if l.len() >= MOST { l.remove(0); }
        l.push((new.clone(), Instant::now()));
        new
    }
    /// With a new key everybody has to log in again.
    pub fn forget(&self) { self.list.lock().unwrap().clear(); }
    fn leave(&self, cookies: &str) { if let Some(w) = self.word(cookies) { self.list.lock().unwrap().retain(|x| !same(&x.0, w)); } }
    /// No script can read it, and pages from elsewhere cannot make the browser send it along with what changes something.
    fn header(&self, word: &str, seconds: u64, rq: &Request) -> String {
        let https = rq.origin.as_deref().is_some_and(|o| o.to_ascii_lowercase().starts_with("https://"));
        format!("Set-Cookie: {}={word}; Path=/; Max-Age={seconds}; HttpOnly; SameSite=Lax{}\r\n", self.cookie, if https { "; Secure" } else { "" })
    }
    /// Whether the body of a request is worth keeping: from who is not logged in only what may be a key.
    pub fn hears(&self, rq: &Request, len: usize) -> bool { if rq.path == "/api/login" { len <= LONGEST } else { self.inside(&rq.cookie) } }
    /// What comes before the page: true if the request has been answered here, false if whoever asks is logged in, or asks for what the login page is made of.
    pub fn gate(&self, s: &mut TcpStream, rq: &Request, key: &Key) -> std::io::Result<bool> {
        let json = "application/json";
        match (rq.method.as_str(), rq.path.as_str()) {
            ("POST", "/api/login") => {
                let said = std::str::from_utf8(&rq.body).ok().and_then(|t| J::parse(t).ok()).and_then(|b| b.get("key").and_then(J::str).map(String::from)).unwrap_or_default();
                if key.is(&said) { reply_with(s, 200, json, "{}", rq.keep, &self.header(&self.enter(), LASTS.as_secs(), rq))?; return Ok(true); }
                std::thread::sleep(WRONG); // so that not many can be tried
                reply(s, 401, json, &format!("{{\"error\":{}}}", q("This is not the key.")), rq.keep)?;
            }
            ("POST", "/api/logout") => { self.leave(&rq.cookie); reply_with(s, 200, json, "{}", rq.keep, &self.header("", 0, rq))?; }
            ("GET", "/ui.css" | "/icon.svg" | "/login.js") => return Ok(false),
            _ if self.inside(&rq.cookie) => return Ok(false),
            ("GET", "/") => reply(s, 200, "text/html", &page(), rq.keep)?,
            _ => reply(s, 401, json, &format!("{{\"error\":{}}}", q("Log in first.")), rq.keep)?,
        }
        Ok(true)
    }
}
/// The login page, with the name as it stands on the page itself.
fn page() -> String {
    let index = include_str!("page/index.html");
    let name = index.find("<h1>").zip(index.find("</h1>")).map_or("", |(a, b)| &index[a..b]);
    include_str!("page/login.html").replace("<h1>", name)
}
/// 256 bits nobody can guess: SipHash with keys that Rust takes from the system for every new thread, and each login has a thread of its own.
fn random() -> String {
    let r = RandomState::new();
    (0..4u8).map(|i| { let mut h = r.build_hasher(); h.write_u8(i); format!("{:016x}", h.finish()) }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn only_who_logged_in() {
        let l = Login::new(8080);
        let (a, b) = (l.enter(), l.enter());
        assert!(a.len() == 64 && a != b);
        assert!(l.inside(&format!("x=1; pyroclast-8080={a}")) && l.inside(&format!("pyroclast-8080={b}; y=2")));
        for c in [String::new(), "pyroclast-8080=".into(), "pyroclast-8080".into(), format!("pyroclast-8083={a}"), format!("pyroclast-8080={}", &a[..63]), format!("pyroclast-8080={a}0"), format!("x={a}")] { assert!(!l.inside(&c), "{c}"); }
        l.leave(&format!("pyroclast-8080={a}"));
        assert!(!l.inside(&format!("pyroclast-8080={a}")) && l.inside(&format!("pyroclast-8080={b}")));
        for _ in 0..MOST { l.enter(); }
        assert!(!l.inside(&format!("pyroclast-8080={b}")) && l.list.lock().unwrap().len() == MOST);
    }
    #[test] fn before_the_login_only_a_key_is_read() {
        let l = Login::new(8080);
        let ask = |path: &str, cookie: String, len| l.hears(&Request { method: "POST".into(), path: path.into(), query: String::new(), origin: None, host: String::new(), bearer: None, cookie, keep: true, body: vec![] }, len);
        assert!(ask("/api/login", String::new(), 30) && !ask("/api/login", String::new(), LONGEST + 1));
        assert!(!ask("/api/chats/save", String::new(), 30) && ask("/api/chats/save", format!("pyroclast-8080={}", l.enter()), 100 << 20));
    }
    #[test] fn the_login_page_has_the_name_and_nothing_of_the_page() {
        let p = page();
        assert!(p.contains("aria-label=\"Pyroclast\"") && p.matches("<h1>").count() == 1 && p.matches("</h1>").count() == 1);
        assert!(p.contains("/login.js") && !p.contains("/ui.js") && !p.contains("/chat.js"));
    }
}
