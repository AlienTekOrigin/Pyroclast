// The key of --api-key. With it the API answers only requests that carry it, and the page of `serve --ui` asks for it first (ui/login.rs).
// Without it nobody is asked for anything.
use crate::logging;
use crate::server::Request;

pub struct Key(String);
impl Key {
    /// --api-key, or else PYROCLAST_API_KEY, which does not show in the list of processes. An empty variable counts as none.
    pub fn of(a: &crate::Args) -> Result<Option<Key>, String> {
        let around = || std::env::var_os("PYROCLAST_API_KEY").filter(|k| !k.is_empty()).map(|k| ("PYROCLAST_API_KEY", k.to_string_lossy().into_owned()));
        a.str("api-key").map(|k| ("--api-key", k.to_string())).or_else(around).map(|(from, k)| Key::new(k).map_err(|e| format!("{from}: {e}"))).transpose()
    }
    /// It has to stand in a line of a request, as one word.
    pub fn new(k: String) -> Result<Key, String> {
        if k.is_empty() || !k.bytes().all(|b| b.is_ascii_graphic()) { return Err("a key is made of letters, digits and signs, without spaces".into()); }
        Ok(Key(k))
    }
    pub fn warn(&self) { if self.0.len() < 12 { logging::warn("this key is short, so it can be guessed; 20 characters or more are better"); } }
    pub fn is(&self, said: &str) -> bool { same(&self.0, said) }
    /// Whether a request carries it as OpenAI's programs send it: Authorization: Bearer KEY.
    pub fn sent(&self, q: &Request) -> bool { q.bearer.as_deref().is_some_and(|k| self.is(k)) }
    /// The line for a request of our own.
    pub fn line(&self) -> String { format!("Authorization: Bearer {}\r\n", self.0) }
    pub fn text(&self) -> &str { &self.0 }
}
/// Takes as long wherever the first difference is, so the time does not say how much of a guess was right.
pub fn same(a: &str, b: &str) -> bool { a.len() == b.len() && std::hint::black_box(a.bytes().zip(b.bytes()).fold(0, |d, (x, y)| d | (x ^ y))) == 0 }

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn only_the_whole_key() {
        let k = Key::new("sk-Abc_123.456".into()).unwrap();
        assert!(k.is("sk-Abc_123.456") && k.line() == "Authorization: Bearer sk-Abc_123.456\r\n");
        for x in ["", "sk-Abc_123.45", "sk-Abc_123.4567", "sk-abc_123.456", " sk-Abc_123.456", "Bearer sk-Abc_123.456"] { assert!(!k.is(x), "{x}"); }
        for x in ["", "two words", "tab\t", "line\r\nX: y", "schlüssel"] { assert!(Key::new(x.into()).is_err(), "{x:?}"); }
    }
    #[test] fn from_the_command_line() {
        let of = |t: &[&str]| Key::of(&crate::Args::parse(t.iter().map(|x| x.to_string())).unwrap());
        assert!(of(&["serve", "--ui", "--api-key", "abc"]).unwrap().unwrap().is("abc"));
        assert!(of(&["serve", "--api-key", ""]).err().unwrap().starts_with("--api-key"));
    }
}
