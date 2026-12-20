// JSON for the server: keeps key order and the exact spelling of numbers, so tool definitions reach the model unchanged.

#[derive(Clone, Debug, PartialEq)]
pub enum J { Null, Bool(bool), Num(String), Str(String), Arr(Vec<J>), Obj(Vec<(String, J)>) }

impl J {
    pub fn parse(text: &str) -> Result<J, String> {
        let mut p = Parser { s: text.as_bytes(), text, i: 0 };
        let v = p.value(0)?;
        p.ws();
        if p.i < p.s.len() { return Err(format!("unexpected text at byte {}", p.i)); }
        Ok(v)
    }
    pub fn get(&self, key: &str) -> Option<&J> {
        match self { J::Obj(o) => o.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v).filter(|v| **v != J::Null), _ => None }
    }
    pub fn str(&self) -> Option<&str> { if let J::Str(s) = self { Some(s) } else { None } }
    pub fn num(&self) -> Option<f64> { if let J::Num(n) = self { n.parse().ok() } else { None } }
    pub fn arr(&self) -> &[J] { if let J::Arr(a) = self { a } else { &[] } }
    pub fn is_true(&self) -> bool { *self == J::Bool(true) }
    /// Python's json.dumps(ensure_ascii=False): the layout the model was trained on.
    pub fn python(&self) -> String { let mut s = String::new(); self.write(&mut s); s }
    /// Keys in alphabetical order and numbers in one spelling, to compare two values.
    pub fn sorted(&self) -> J {
        match self {
            J::Num(n) => J::Num(if n.contains(['.', 'e', 'E']) { n.parse::<f64>().map_or(n.clone(), |x| x.to_string()) } else { n.clone() }),
            J::Arr(a) => J::Arr(a.iter().map(|x| x.sorted()).collect()),
            J::Obj(o) => { let mut o: Vec<_> = o.iter().map(|(k, v)| (k.clone(), v.sorted())).collect(); o.sort_by(|a, b| a.0.cmp(&b.0)); J::Obj(o) }
            x => x.clone(),
        }
    }
    fn write(&self, o: &mut String) {
        match self {
            J::Null => o.push_str("null"),
            J::Bool(b) => o.push_str(if *b { "true" } else { "false" }),
            J::Num(n) => o.push_str(n),
            J::Str(s) => quote(s, o),
            J::Arr(a) => { o.push('['); for (i, v) in a.iter().enumerate() { if i > 0 { o.push_str(", "); } v.write(o); } o.push(']'); }
            J::Obj(m) => { o.push('{'); for (i, (k, v)) in m.iter().enumerate() { if i > 0 { o.push_str(", "); } quote(k, o); o.push_str(": "); v.write(o); } o.push('}'); }
        }
    }
}

fn quote(s: &str, o: &mut String) {
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            '\u{8}' => o.push_str("\\b"),
            '\u{c}' => o.push_str("\\f"),
            c if (c as u32) < 32 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
}
/// `s` as a JSON string, quotes included.
pub fn q(s: &str) -> String { let mut o = String::with_capacity(s.len() + 2); quote(s, &mut o); o }

struct Parser<'a> { s: &'a [u8], text: &'a str, i: usize }
impl Parser<'_> {
    fn ws(&mut self) { while matches!(self.s.get(self.i), Some(b' ' | b'\n' | b'\r' | b'\t')) { self.i += 1; } }
    fn err<T>(&self, what: &str) -> Result<T, String> { Err(format!("{what} at byte {}", self.i)) }
    fn word(&mut self, w: &str, v: J) -> Result<J, String> {
        if self.s[self.i..].starts_with(w.as_bytes()) { self.i += w.len(); Ok(v) } else { self.err("unknown word") }
    }
    fn value(&mut self, depth: usize) -> Result<J, String> {
        if depth > 256 { return self.err("nested too deeply"); }
        self.ws();
        match self.s.get(self.i) {
            None => self.err("unexpected end"),
            Some(b'n') => self.word("null", J::Null),
            Some(b't') => self.word("true", J::Bool(true)),
            Some(b'f') => self.word("false", J::Bool(false)),
            Some(b'"') => Ok(J::Str(self.string()?)),
            Some(b'[') => {
                self.i += 1;
                let mut a = vec![];
                self.ws();
                if self.s.get(self.i) == Some(&b']') { self.i += 1; return Ok(J::Arr(a)); }
                loop {
                    a.push(self.value(depth + 1)?);
                    self.ws();
                    match self.s.get(self.i) { Some(b',') => self.i += 1, Some(b']') => { self.i += 1; return Ok(J::Arr(a)); } _ => return self.err("expected , or ]") }
                }
            }
            Some(b'{') => {
                self.i += 1;
                let mut o = vec![];
                self.ws();
                if self.s.get(self.i) == Some(&b'}') { self.i += 1; return Ok(J::Obj(o)); }
                loop {
                    self.ws();
                    if self.s.get(self.i) != Some(&b'"') { return self.err("expected a key"); }
                    let k = self.string()?;
                    self.ws();
                    if self.s.get(self.i) != Some(&b':') { return self.err("expected :"); }
                    self.i += 1;
                    o.push((k, self.value(depth + 1)?));
                    self.ws();
                    match self.s.get(self.i) { Some(b',') => self.i += 1, Some(b'}') => { self.i += 1; return Ok(J::Obj(o)); } _ => return self.err("expected , or }") }
                }
            }
            Some(b'-' | b'0'..=b'9') => {
                let a = self.i;
                while matches!(self.s.get(self.i), Some(b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')) { self.i += 1; }
                let n = &self.text[a..self.i];
                if n.parse::<f64>().is_err() { return self.err("bad number"); }
                Ok(J::Num(n.into()))
            }
            Some(_) => self.err("unexpected character"),
        }
    }
    fn hex(&mut self) -> Result<u32, String> {
        let h = self.s.get(self.i..self.i + 4).filter(|h| h.iter().all(|c| c.is_ascii_hexdigit()));
        let Some(h) = h else { return self.err("bad \\u escape") };
        self.i += 4;
        Ok(h.iter().fold(0, |v, &c| v * 16 + (c as char).to_digit(16).unwrap()))
    }
    fn string(&mut self) -> Result<String, String> {
        self.i += 1;
        let mut o = String::new();
        loop {
            let a = self.i;
            while !matches!(self.s.get(self.i), None | Some(b'"' | b'\\' | 0..=31)) { self.i += 1; }
            o.push_str(&self.text[a..self.i]); // stops only at ASCII, so always between characters
            match self.s.get(self.i) {
                Some(b'"') => { self.i += 1; return Ok(o); }
                Some(b'\\') => {
                    let c = self.s.get(self.i + 1).copied();
                    self.i += 2;
                    match c {
                        Some(b'n') => o.push('\n'), Some(b't') => o.push('\t'), Some(b'r') => o.push('\r'),
                        Some(b'b') => o.push('\u{8}'), Some(b'f') => o.push('\u{c}'),
                        Some(c @ (b'"' | b'\\' | b'/')) => o.push(c as char),
                        Some(b'u') => {
                            let mut u = self.hex()?;
                            if (0xD800..0xDC00).contains(&u) && self.s[self.i..].starts_with(b"\\u") {
                                let back = self.i;
                                self.i += 2;
                                let l = self.hex()?;
                                if (0xDC00..0xE000).contains(&l) { u = 0x10000 + ((u - 0xD800) << 10) + (l - 0xDC00); } else { self.i = back; }
                            }
                            o.push(char::from_u32(u).unwrap_or('\u{FFFD}')); // half of a pair alone is no character
                        }
                        _ => return self.err("bad escape"),
                    }
                }
                Some(_) => { o.push(self.s[self.i] as char); self.i += 1; } // a raw control character: be lenient
                None => return self.err("unfinished string"),
            }
        }
    }
}
