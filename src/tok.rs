// The Tekken v15 tokenizer, read from the GGUF metadata.
use crate::gguf::{Gguf, Value};
use crate::unicode::RUNS;
use std::collections::HashMap;

pub const BOS: u32 = 1;
pub const EOS: u32 = 2;
pub const INST: u32 = 3;
pub const INST_END: u32 = 4;
pub const TOOLS: u32 = 5;
pub const TOOLS_END: u32 = 6;
pub const RESULTS: u32 = 7;
pub const RESULTS_END: u32 = 8;
pub const CALLS: u32 = 9;
pub const IMG: u32 = 10;
pub const IMG_END: u32 = 13;
pub const SYS: u32 = 17;
pub const SYS_END: u32 = 18;
pub const ARGS: u32 = 32;
pub const CALL_ID: u32 = 33;
pub const THINK: u32 = 34;
pub const THINK_END: u32 = 35;
pub const SETTINGS: u32 = 36;
pub const SETTINGS_END: u32 = 37;

pub struct Tokenizer { bytes: Vec<Vec<u8>>, rank: HashMap<Vec<u8>, u32>, specials: u32, ascii: [u8; 128] }

fn class(c: char) -> u8 { RUNS[RUNS.partition_point(|r| r.0 <= c as u32) - 1].1 }

impl Tokenizer {
    pub fn load(g: &Gguf) -> Result<Tokenizer, String> {
        let Some(Value::Strs(toks)) = g.meta.get("tokenizer.ggml.tokens") else { return Err("the model file has no tokenizer".into()) };
        let Some(Value::Ints(types)) = g.meta.get("tokenizer.ggml.token_type") else { return Err("the model file has no token types".into()) };
        let specials = types.iter().take_while(|&&t| t == 3).count() as u32;
        // GPT-2 byte-to-character table, reversed
        let mut back: HashMap<char, u8> = HashMap::new();
        let mut extra = 0;
        for b in 0..=255u8 {
            if matches!(b, 33..=126 | 161..=172 | 174..=255) { back.insert(b as char, b); }
            else { back.insert(char::from_u32(256 + extra).unwrap(), b); extra += 1; }
        }
        let mut bytes = Vec::with_capacity(toks.len());
        let mut rank = HashMap::with_capacity(toks.len());
        for (i, t) in toks.iter().enumerate() {
            if (i as u32) < specials { bytes.push(t.clone()); continue; }
            let raw: Vec<u8> = String::from_utf8_lossy(t).chars().map(|c| back.get(&c).copied().ok_or_else(|| format!("token {i} is not byte-encoded"))).collect::<Result<_, _>>()?;
            rank.insert(raw.clone(), i as u32 - specials);
            bytes.push(raw);
        }
        let mut ascii = [0; 128];
        for (i, a) in ascii.iter_mut().enumerate() { *a = class(i as u8 as char); }
        Ok(Tokenizer { bytes, rank, specials, ascii })
    }
    pub fn bytes(&self, id: u32) -> &[u8] { self.bytes.get(id as usize).map_or(&[], |b| b) }
    pub fn is_special(&self, id: u32) -> bool { id < self.specials }
    pub fn specials(&self) -> u32 { self.specials }
    fn cls(&self, c: char) -> u8 { if (c as u32) < 128 { self.ascii[c as usize] } else { class(c) } }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let ch: Vec<(usize, char)> = text.char_indices().collect();
        let cs: Vec<(char, u8)> = ch.iter().map(|&(_, c)| (c, self.cls(c))).collect();
        let mut out = Vec::with_capacity(text.len() / 3);
        let mut i = 0;
        while i < cs.len() {
            let j = split(&cs, i);
            let end = if j < ch.len() { ch[j].0 } else { text.len() };
            self.bpe(&text.as_bytes()[ch[i].0..end], &mut out);
            i = j;
        }
        out
    }

    fn bpe(&self, p: &[u8], out: &mut Vec<u32>) {
        if let Some(&r) = self.rank.get(p) { out.push(r + self.specials); return; }
        const NONE: u32 = u32::MAX;
        // parts as a linked list over byte positions, best pair from a heap: n log n even for very long runs
        let n = p.len();
        let mut next: Vec<usize> = (1..=n).collect();
        let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut rk = vec![NONE; n];
        let pair = |next: &[usize], i: usize| -> u32 {
            let m = next[i];
            if m >= n { NONE } else { self.rank.get(&p[i..next[m]]).copied().unwrap_or(NONE) }
        };
        let mut heap = std::collections::BinaryHeap::new();
        for i in 0..n {
            rk[i] = pair(&next, i);
            if rk[i] != NONE { heap.push(std::cmp::Reverse((rk[i], i))); }
        }
        while let Some(std::cmp::Reverse((r, i))) = heap.pop() {
            if rk[i] != r { continue; } // stale entry
            let m = next[i];
            next[i] = next[m];
            if next[i] < n { prev[next[i]] = i; }
            rk[m] = NONE;
            rk[i] = pair(&next, i);
            if rk[i] != NONE { heap.push(std::cmp::Reverse((rk[i], i))); }
            if prev[i] < n {
                let q = prev[i];
                rk[q] = pair(&next, q);
                if rk[q] != NONE { heap.push(std::cmp::Reverse((rk[q], q))); }
            }
        }
        let mut i = 0;
        while i < n { out.push(self.rank.get(&p[i..next[i]]).map_or(0, |r| r + self.specials)); i = next[i]; }
    }
}

/// End of the piece starting at `i`: the Tekken v15 pattern, alternative by alternative.
fn split(s: &[(char, u8)], i: usize) -> usize {
    let n = s.len();
    let upper = |k: usize| matches!(s[k].1, 1 | 3 | 4); // Lu Lt Lm Lo M
    let lower = |k: usize| matches!(s[k].1, 2 | 3 | 4); // Ll Lm Lo M
    let letter = |k: usize| matches!(s[k].1, 1 | 2 | 3);
    let nl = |k: usize| matches!(s[k].0, '\r' | '\n');
    let ws = |k: usize| s[k].0.is_whitespace();
    let run = |mut k: usize, f: &dyn Fn(usize) -> bool| { while k < n && f(k) { k += 1; } k };
    let prefix = !nl(i) && !letter(i) && s[i].1 != 5;
    for start in [if prefix { i + 1 } else { i }, i] {
        let u = run(start, &upper);
        let l = run(u, &lower);
        if l > u || (u > start && lower(u - 1)) { return l; }
        // [upper]*[lower]+ can also give back: "ªB" stops after the last char that is in both classes
        if let Some(k) = (start..u).rev().find(|&k| lower(k)) { return k + 1; }
    }
    for start in [if prefix { i + 1 } else { i }, i] {
        let u = run(start, &upper);
        if u > start { return run(u, &lower); }
    }
    if s[i].1 == 5 {
        let r = (run(i, &|k| s[k].1 == 5) - i) % 3;
        return i + if r == 0 { 3 } else { r };
    }
    let start = if s[i].0 == ' ' { i + 1 } else { i };
    let j = run(start, &|k| !ws(k) && !letter(k) && s[k].1 != 5);
    if j > start { return run(j, &|k| nl(k) || s[k].0 == '/'); }
    let e = run(i, &ws);
    if let Some(k) = (i..e).rev().find(|&k| nl(k)) { return k + 1; }
    if e == n || e - i < 2 { e.max(i + 1) } else { e - 1 }
}
