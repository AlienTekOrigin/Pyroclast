// Who has logged in to the page of `serve --ui`, if there is a key (key.rs). The key is asked for once; after that a cookie stands for it, a random word
// that is worth nothing elsewhere. Sessions are kept as hashes in a private file so they survive a restart.
use super::{fetch, reply, reply_with, settings};
use crate::json::{q, J};
use crate::key::{same, Key};
use crate::server::{Request, WRONG};
use std::hash::{BuildHasher, Hasher, RandomState};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const LASTS: Duration = Duration::from_secs(30 * 24 * 3600);
const MOST: usize = 200; // logins; the oldest gives way
const LONGEST: usize = 64 << 10; // of what is sent to log in

#[derive(Clone)]
struct Session { hash: String, key_hash: String, expires: u64 }
pub struct Login { cookie: String, list: Mutex<Vec<Session>>, file: Option<PathBuf> }
impl Login {
    /// `port`: browsers send a cookie to every port of a PC, so two of these programs need two names.
    /// In-memory sessions are for tests; production uses `persistent`.
    pub fn new(port: u16) -> Login { Login { cookie: format!("pyroclast-{port}"), list: Mutex::default(), file: None } }
    /// Load sessions from the data root. A bad file is an error rather than a reason to let somebody in.
    pub fn persistent(port: u16, root: &Path) -> Result<Login, String> {
        std::fs::create_dir_all(root).map_err(|e| format!("{}: {e}", root.display()))?;
        let file = root.join(format!("sessions-{port}.json"));
        let list = load(&file)?;
        Ok(Login { cookie: format!("pyroclast-{port}"), list: Mutex::new(list), file: Some(file) })
    }
    fn word<'a>(&self, cookies: &'a str) -> Option<&'a str> { cookies.split(';').filter_map(|c| c.trim().split_once('=')).find(|c| c.0 == self.cookie).map(|c| c.1) }
    fn inside(&self, cookies: &str, key: &Key) -> bool {
        let Some(w) = self.word(cookies) else { return false };
        let hash = fetch::sha256_bytes(w.as_bytes());
        let key_hash = fetch::sha256_bytes(key.text().as_bytes());
        self.list.lock().unwrap().iter().any(|s| s.expires > now() && same(&s.hash, &hash) && same(&s.key_hash, &key_hash))
    }
    fn enter(&self, key: &Key) -> Result<String, String> {
        let new = random();
        let mut l = self.list.lock().unwrap();
        l.retain(|s| s.expires > now());
        if l.len() >= MOST { l.remove(0); }
        let mut next = l.clone();
        next.push(Session { hash: fetch::sha256_bytes(new.as_bytes()), key_hash: fetch::sha256_bytes(key.text().as_bytes()), expires: now() + LASTS.as_secs() });
        self.save(&next)?;
        *l = next;
        Ok(new)
    }
    /// With a new key everybody has to log in again. The key hash also makes old sessions invalid if a write fails.
    pub fn forget(&self) {
        let mut l = self.list.lock().unwrap();
        l.clear();
        let _ = self.save(&l);
    }
    fn leave(&self, cookies: &str) -> Result<(), String> {
        let Some(w) = self.word(cookies) else { return Ok(()) };
        let hash = fetch::sha256_bytes(w.as_bytes());
        let mut l = self.list.lock().unwrap();
        let mut next = l.clone();
        next.retain(|s| !same(&s.hash, &hash));
        self.save(&next)?;
        *l = next;
        Ok(())
    }
    fn save(&self, sessions: &[Session]) -> Result<(), String> {
        let Some(file) = &self.file else { return Ok(()) };
        let j = J::Arr(sessions.iter().map(|s| J::Obj(vec![
            ("hash".into(), J::Str(s.hash.clone())),
            ("key_hash".into(), J::Str(s.key_hash.clone())),
            ("expires".into(), J::Num(s.expires.to_string())),
        ])).collect());
        settings::replace_private(file, &j.python())
    }
    /// No script can read it, and pages from elsewhere cannot make the browser send it along with what changes something.
    fn header(&self, word: &str, seconds: u64, rq: &Request) -> String {
        let https = rq.origin.as_deref().is_some_and(|o| o.to_ascii_lowercase().starts_with("https://"));
        format!("Set-Cookie: {}={word}; Path=/; Max-Age={seconds}; HttpOnly; SameSite=Lax{}\r\n", self.cookie, if https { "; Secure" } else { "" })
    }
    /// Whether the body of a request is worth keeping: from who is not logged in only what may be a key.
    pub fn hears(&self, rq: &Request, len: usize, key: Option<&Key>) -> bool {
        if rq.path == "/api/login" { len <= LONGEST } else { key.is_some_and(|key| self.inside(&rq.cookie, key)) }
    }
    /// What comes before the page: true if the request has been answered here, false if whoever asks is logged in, or asks for what the login page is made of.
    pub fn gate(&self, s: &mut TcpStream, rq: &Request, key: &Key) -> std::io::Result<bool> {
        let json = "application/json";
        match (rq.method.as_str(), rq.path.as_str()) {
            ("POST", "/api/login") => {
                let said = std::str::from_utf8(&rq.body).ok().and_then(|t| J::parse(t).ok()).and_then(|b| b.get("key").and_then(J::str).map(String::from)).unwrap_or_default();
                if key.is(&said) {
                    let new = self.enter(key).map_err(io_error)?;
                    reply_with(s, 200, json, "{}", rq.keep, &self.header(&new, LASTS.as_secs(), rq))?;
                    return Ok(true);
                }
                std::thread::sleep(WRONG); // so that not many can be tried
                reply(s, 401, json, &format!("{{\"error\":{}}}", q("This is not the key.")), rq.keep)?;
            }
            ("POST", "/api/logout") => {
                self.leave(&rq.cookie).map_err(io_error)?;
                reply_with(s, 200, json, "{}", rq.keep, &self.header("", 0, rq))?;
            }
            ("GET", "/ui.css" | "/icon.svg" | "/login.js") => return Ok(false),
            _ if self.inside(&rq.cookie, key) => return Ok(false),
            ("GET", "/") => reply(s, 200, "text/html", &page(), rq.keep)?,
            _ => reply(s, 401, json, &format!("{{\"error\":{}}}", q("Log in first.")), rq.keep)?,
        }
        Ok(true)
    }
}

fn valid_hash(s: &str) -> bool { s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()) }
fn now() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs()) }
fn io_error(e: String) -> std::io::Error { std::io::Error::new(std::io::ErrorKind::Other, e) }

fn load(file: &Path) -> Result<Vec<Session>, String> {
    let text = match std::fs::read_to_string(file) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(vec![]),
        Err(e) => return Err(format!("{}: {e}", file.display())),
    };
    if text.is_empty() { return Ok(vec![]); }
    let wrong = |e: String| format!("{}: {e}", file.display());
    let j = J::parse(&text).map_err(|e| wrong(e))?;
    let J::Arr(items) = &j else { return Err(wrong("invalid session file".into())); };
    let mut out = vec![];
    for item in items {
        let hash = item.get("hash").and_then(J::str).ok_or_else(|| wrong("missing session hash".into()))?;
        let key_hash = item.get("key_hash").and_then(J::str).ok_or_else(|| wrong("missing key hash".into()))?;
        let expires = item.get("expires").and_then(J::num).ok_or_else(|| wrong("missing expiry".into()))?;
        if !valid_hash(hash) || !valid_hash(key_hash) || !expires.is_finite() || expires < 0.0 { return Err(wrong("invalid session".into())); }
        let expires = expires as u64;
        if expires > now() { out.push(Session { hash: hash.into(), key_hash: key_hash.into(), expires }); }
    }
    Ok(out)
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

    fn key() -> Key { Key::new("test-key".into()).unwrap() }

    #[test] fn only_who_logged_in() {
        let l = Login::new(8080);
        let key = key();
        let (a, b) = (l.enter(&key).unwrap(), l.enter(&key).unwrap());
        assert!(a.len() == 64 && a != b);
        assert!(l.inside(&format!("x=1; pyroclast-8080={a}"), &key) && l.inside(&format!("pyroclast-8080={b}; y=2"), &key));
        for c in [String::new(), "pyroclast-8080=".into(), "pyroclast-8080".into(), format!("pyroclast-8083={a}"), format!("pyroclast-8080={}", &a[..63]), format!("pyroclast-8080={a}0"), format!("x={a}")] { assert!(!l.inside(&c, &key), "{c}"); }
        l.leave(&format!("pyroclast-8080={a}")).unwrap();
        assert!(!l.inside(&format!("pyroclast-8080={a}"), &key) && l.inside(&format!("pyroclast-8080={b}"), &key));
        for _ in 0..MOST { l.enter(&key).unwrap(); }
        assert!(!l.inside(&format!("pyroclast-8080={b}"), &key) && l.list.lock().unwrap().len() == MOST);
    }
    #[test] fn before_the_login_only_a_key_is_read() {
        let l = Login::new(8080);
        let key = key();
        let ask = |path: &str, cookie: String, len| l.hears(&Request { method: "POST".into(), path: path.into(), query: String::new(), origin: None, host: String::new(), bearer: None, cookie, keep: true, body: vec![] }, len, Some(&key));
        assert!(ask("/api/login", String::new(), 30) && !ask("/api/login", String::new(), LONGEST + 1));
        assert!(!ask("/api/chats/save", String::new(), 30) && ask("/api/chats/save", format!("pyroclast-8080={}", l.enter(&key).unwrap()), 100 << 20));
    }
    #[test] fn sessions_survive_restart() {
        let root = std::env::temp_dir().join(format!("pyroclast-login-restart-{}", random()));
        let key = key();
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("sessions-8080.json"), "").unwrap();
        let l = Login::persistent(8080, &root).unwrap();
        let token = l.enter(&key).unwrap();
        let cookie = format!("pyroclast-8080={token}");
        assert!(l.inside(&cookie, &key));
        assert!(!std::fs::read_to_string(root.join("sessions-8080.json")).unwrap().contains(token.as_str()));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(root.join("sessions-8080.json")).unwrap().permissions().mode() & 0o777, 0o600);
        }
        drop(l);
        let l = Login::persistent(8080, &root).unwrap();
        assert!(l.inside(&cookie, &key));
        let other = Key::new("other-key".into()).unwrap();
        assert!(!l.inside(&cookie, &other));
        l.leave(&cookie).unwrap();
        drop(l);
        let l = Login::persistent(8080, &root).unwrap();
        assert!(!l.inside(&cookie, &key));
        let _ = std::fs::remove_dir_all(root);
    }
    #[test] fn the_login_page_has_the_name_and_nothing_of_the_page() {
        let p = page();
        assert!(p.contains("aria-label=\"Pyroclast\"") && p.matches("<h1>").count() == 1 && p.matches("</h1>").count() == 1);
        assert!(p.contains("/login.js") && !p.contains("/ui.js") && !p.contains("/chat.js"));
    }
}
