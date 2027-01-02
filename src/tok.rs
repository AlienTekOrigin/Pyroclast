// The tokenizers, read from the GGUF metadata: Tekken v15 (NemoChonk), Qwen3.5 (Qwen4), DeepSeek's and Muse Glimmer's, which cuts text like
// GPT-4o's. All are byte-level BPE and differ in how text is cut into pieces first, and in where the control tokens are.
// Gemma 4's joins characters instead of bytes, in the order of a list of its own, and does not cut text into words: see `Joins`.
use crate::gguf::{Gguf, Value};
use crate::unicode::{RUNS, SIGNS};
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

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Family { Tekken, Qwen, Muse, DeepSeek, Gemma, Hy4 }
impl Family {
    /// By the header of a model's file.
    pub fn of(g: &Gguf) -> Family {
        match g.meta.get("tokenizer.ggml.pre") { Some(Value::Str(p)) if p.starts_with(b"qwen") => Family::Qwen, Some(Value::Str(p)) if p == b"llama4" || p == b"inkling2" => Family::Muse, Some(Value::Str(p)) if p == b"joyai-llm" => Family::DeepSeek, Some(Value::Str(p)) if p == b"hy_v4" => Family::Hy4, _ if matches!(g.meta.get("tokenizer.ggml.model"), Some(Value::Str(m)) if m == b"gemma4") => Family::Gemma, _ => Family::Tekken }
    }
}
/// The control tokens the engine asks for. Muse has none for thoughts and tool calls: there `think` and the others are never written.
#[derive(Clone, Copy)]
pub struct Control { pub eos: u32, pub think: u32, pub think_end: u32, pub calls: u32 }
pub mod qwen {
    pub const END_OF_TEXT: u32 = 248044;
    pub const START: u32 = 248045;
    pub const END: u32 = 248046;
    pub const SEE: u32 = 248053;
    pub const SEE_END: u32 = 248054;
    pub const IMG: u32 = 248056;
    pub const CALL: u32 = 248058;
    pub const CALL_END: u32 = 248059;
    pub const THINK: u32 = 248068;
    pub const THINK_END: u32 = 248069;
}

pub mod muse {
    pub const BEGIN: u32 = 200000;
    pub const END_OF_TEXT: u32 = 200001;
    pub const END_OF_MESSAGE: u32 = 200007;
    pub const END_OF_TURN: u32 = 200008;
    pub const PAD: u32 = 200018;
    pub const START: u32 = 200022;
    pub const MESSAGE: u32 = 200023;
    pub const IMG_START: u32 = 200080;
    pub const IMG_END: u32 = 200081;
    pub const IMG: u32 = 200092;
}

pub mod deepseek {
    pub const BEGIN: u32 = 0;
    pub const END: u32 = 1;
    pub const PAD: u32 = 2;
    pub const USUAL_END: u32 = 128000;
    pub const SYSTEM: u32 = 128799;
    pub const USER: u32 = 128803;
    pub const ASSISTANT: u32 = 128804;
    pub const THINK: u32 = 128821;
    pub const THINK_END: u32 = 128822;
    pub const DSML: u32 = 128825;
    pub const REMINDER: u32 = 128828;
    pub const IMG: u32 = 129264;
}

pub mod hy4 {
    pub const START: u32 = 120000;
    pub const MIDDLE: u32 = 120001;
    pub const PAD: u32 = 120002;
    pub const END: u32 = 120025;
    pub const THINK: u32 = 120029;
    pub const THINK_END: u32 = 120030;
    pub const TOOL_CALL: u32 = 120033;
    pub const TOOL_CALL_END: u32 = 120034;
    pub const TOOL_CALLS: u32 = 120035;
    pub const TOOL_CALLS_END: u32 = 120036;
    pub const TOOL_RESPONSE: u32 = 120037;
    pub const TOOL_RESPONSE_END: u32 = 120038;
    pub const REASONING_MODE: u32 = 120039;
    pub const ARG_KEY: u32 = 120040;
    pub const ARG_KEY_END: u32 = 120041;
    pub const ARG_VALUE: u32 = 120042;
    pub const ARG_VALUE_END: u32 = 120043;
    pub const IMAGE_START: u32 = 120118;
    pub const IMAGE_END: u32 = 120119;
    pub const IMAGE_PAD: u32 = 120120;
    pub const IMAGE_NEWLINE: u32 = 120121;
    pub const VIDEO_START: u32 = 120122;
    pub const VIDEO_END: u32 = 120123;
    pub const VIDEO_PAD: u32 = 120124;
}

pub mod gemma {
    pub const EOS: u32 = 1;
    pub const BEGIN: u32 = 2;
    pub const TOOL: u32 = 46;
    pub const TOOL_END: u32 = 47;
    pub const CALL: u32 = 48;
    pub const CALL_END: u32 = 49;
    pub const RESULT: u32 = 50;
    pub const RESULT_END: u32 = 51;
    /// Stands before and after a text within tool calls and their results.
    pub const QUOTE: u32 = 52;
    pub const THINK_ON: u32 = 98;
    pub const CHANNEL: u32 = 100;
    pub const CHANNEL_END: u32 = 101;
    pub const TURN: u32 = 105;
    pub const TURN_END: u32 = 106;
    pub const BYTES: u32 = 238; // <0x00>, and the other bytes after it
    pub const IMG_START: u32 = 255999;
    pub const IMG: u32 = 258880;
    pub const IMG_END: u32 = 258882;
}

/// Gemma's way: a text is a row of characters, and of all neighbours that the list has, the pair that stands first in it is joined, again and
/// again. The list is not in the order of the tokens' numbers. Spaces are written as U+2581; what is no token goes byte by byte.
struct Joins { chars: HashMap<char, u32>, pairs: HashMap<u64, (u32, u32), std::hash::BuildHasherDefault<Mixer>> }
/// For keys that are two token numbers: the usual hash took most of the time.
#[derive(Default)]
struct Mixer(u64);
impl std::hash::Hasher for Mixer {
    fn finish(&self) -> u64 { self.0 }
    fn write(&mut self, _: &[u8]) { unreachable!() }
    fn write_u64(&mut self, x: u64) { let x = (x ^ x >> 29).wrapping_mul(0x9E37_79B9_7F4A_7C15); self.0 = x ^ x >> 32; }
}
impl Joins {
    const SPACE: &str = "\u{2581}";
    fn load(g: &Gguf, toks: &[Vec<u8>], usual: &std::ops::Range<u32>) -> Result<Joins, String> {
        let Some(Value::Strs(list)) = g.meta.get("tokenizer.ggml.merges") else { return Err("the model file does not say which tokens are joined".into()) };
        let of: HashMap<&[u8], u32> = usual.clone().filter(|i| !(gemma::BYTES..gemma::BYTES + 256).contains(i)).map(|i| (&toks[i as usize][..], i)).collect();
        let mut chars = HashMap::new();
        for (t, &i) in &of { if let Ok(t) = std::str::from_utf8(t) { let mut c = t.chars(); if let (Some(x), None) = (c.next(), c.next()) { chars.insert(if t == Self::SPACE { ' ' } else { x }, i); } } }
        let mut pairs = HashMap::with_capacity_and_hasher(list.len(), Default::default());
        for (rank, x) in list.iter().enumerate() {
            let Some(cut) = x.iter().skip(1).position(|&b| b == b' ').map(|i| i + 1) else { return Err(format!("pair {rank} of the tokenizer has no second half")) };
            let (a, b) = (&x[..cut], &x[cut + 1..]);
            let (Some(&i), Some(&j), Some(&k)) = (of.get(a), of.get(b), of.get(&[a, b].concat()[..])) else { return Err(format!("pair {rank} of the tokenizer is made of unknown tokens")) };
            pairs.entry((i as u64) << 32 | j as u64).or_insert((rank as u32, k));
        }
        Ok(Joins { chars, pairs })
    }
    fn encode(&self, text: &str, out: &mut Vec<u32>) {
        const NONE: u32 = u32::MAX;
        // lines and what lies between them, though no pair has a line's end and something else
        let mut rest = text;
        while let Some(first) = rest.chars().next() {
            let n = rest.find(|c: char| (c == '\n') != (first == '\n')).unwrap_or(rest.len());
            let (piece, after) = rest.split_at(n);
            rest = after;
            let mut sign: Vec<char> = piece.chars().map(|c| if c == '\u{2581}' { ' ' } else { c }).collect();
            let mut id: Vec<u32> = sign.iter().map(|c| self.chars.get(c).copied().unwrap_or(NONE)).collect();
            let n = id.len();
            let (mut next, mut prev): (Vec<usize>, Vec<usize>) = ((1..=n).collect(), (0..n).map(|i| i.wrapping_sub(1)).collect());
            let pair = |id: &[u32], next: &[usize], i: usize| if next[i] >= n || id[i] == NONE { (NONE, 0) } else { self.pairs.get(&((id[i] as u64) << 32 | id[next[i]] as u64)).copied().unwrap_or((NONE, 0)) };
            let mut best = vec![(NONE, 0); n];
            let mut heap = std::collections::BinaryHeap::new();
            for i in 0..n { best[i] = pair(&id, &next, i); if best[i].0 != NONE { heap.push(std::cmp::Reverse((best[i].0, i))); } }
            while let Some(std::cmp::Reverse((rank, i))) = heap.pop() {
                if best[i].0 != rank { continue; } // stale entry
                let gone = next[i];
                id[i] = best[i].1;
                next[i] = next[gone];
                if next[i] < n { prev[next[i]] = i; }
                best[gone].0 = NONE;
                for k in [i, prev[i]] { if k < n { best[k] = pair(&id, &next, k); if best[k].0 != NONE { heap.push(std::cmp::Reverse((best[k].0, k))); } } }
            }
            let mut i = 0;
            while i < n {
                if id[i] != NONE { out.push(id[i]); } else { out.extend(std::mem::take(&mut sign[i]).to_string().bytes().map(|b| gemma::BYTES + b as u32)); }
                i = next[i];
            }
        }
    }
}

pub struct Tokenizer { joins: Option<Joins>, pub family: Family, /// Qwen3.8-Flash-Next: Qwen4's tokens, but prompts laid out in another way
    pub next: bool, /// Agnes 3.1 Flash: Qwen4's tokens and layout with a system message of its own
    pub agnes: bool, pub c: Control, bytes: Vec<Vec<u8>>, rank: HashMap<Vec<u8>, u32>, base: u32, usual: std::ops::Range<u32>, ascii: [u8; 128] }

fn class(c: char) -> u8 { RUNS[RUNS.partition_point(|r| r.0 <= c as u32) - 1].1 }

impl Tokenizer {
    pub fn load(g: &Gguf) -> Result<Tokenizer, String> {
        let Some(Value::Strs(toks)) = g.meta.get("tokenizer.ggml.tokens") else { return Err("the model file has no tokenizer".into()) };
        let Some(Value::Ints(types)) = g.meta.get("tokenizer.ggml.token_type") else { return Err("the model file has no token types".into()) };
        let family = Family::of(g);
        let (usual, c) = match family {
            Family::Tekken => (types.iter().take_while(|&&t| t == 3).count() as u32..toks.len() as u32, Control { eos: EOS, think: THINK, think_end: THINK_END, calls: CALLS }),
            Family::Qwen => {
                for (id, want) in [(qwen::END_OF_TEXT, "<|endoftext|>"), (qwen::START, "<|im_start|>"), (qwen::END, "<|im_end|>"), (qwen::SEE, "<|vision_start|>"), (qwen::SEE_END, "<|vision_end|>"), (qwen::IMG, "<|image_pad|>"), (qwen::CALL, "<tool_call>"), (qwen::CALL_END, "</tool_call>"), (qwen::THINK, "<think>"), (qwen::THINK_END, "</think>")] {
                    if toks.get(id as usize).map(|t| &t[..]) != Some(want.as_bytes()) { return Err(format!("token {id} is not {want}: this Qwen tokenizer is not supported")); }
                }
                (0..qwen::END_OF_TEXT, Control { eos: qwen::END, think: qwen::THINK, think_end: qwen::THINK_END, calls: qwen::CALL })
            }
            Family::Muse => {
                for (id, want) in [(muse::BEGIN, "<|begin_of_text|>"), (muse::END_OF_TEXT, "<|end_of_text|>"), (muse::END_OF_MESSAGE, "<|eom|>"), (muse::END_OF_TURN, "<|eot|>"), (muse::START, "<|start|>"), (muse::MESSAGE, "<|message|>"), (muse::IMG_START, "<|image_start|>"), (muse::IMG_END, "<|image_end|>"), (muse::IMG, "<|patch|>")] {
                    if toks.get(id as usize).map(|t| &t[..]) != Some(want.as_bytes()) { return Err(format!("token {id} is not {want}: this tokenizer is not supported")); }
                }
                (0..muse::BEGIN, Control { eos: muse::END_OF_TURN, think: muse::PAD, think_end: muse::PAD, calls: muse::PAD })
            }
            Family::DeepSeek => {
                use deepseek::*;
                for (id, want) in [(BEGIN, "<｜begin▁of▁sentence｜>"), (END, "<｜end▁of▁sentence｜>"), (PAD, "<｜▁pad▁｜>"), (SYSTEM, "<｜System｜>"), (USER, "<｜User｜>"), (ASSISTANT, "<｜Assistant｜>"), (THINK, "<think>"), (THINK_END, "</think>"), (DSML, "｜DSML｜"), (REMINDER, "<｜latest_reminder｜>"), (IMG, "<｜deepseek_image｜>")] {
                    if toks.get(id as usize).map(|t| &t[..]) != Some(want.as_bytes()) { return Err(format!("token {id} is not {want}: this DeepSeek tokenizer is not supported")); }
                }
                if types[PAD as usize + 1..USUAL_END as usize].iter().any(|&t| t != 1) { return Err("the ordinary tokens are not where DeepSeek has them: this tokenizer is not supported".into()); }
                (PAD + 1..USUAL_END, Control { eos: END, think: THINK, think_end: THINK_END, calls: PAD })
            }
            Family::Hy4 => {
                use hy4::*;
                if toks.len() != 120832 { return Err(format!("the Hy4 tokenizer has {} tokens, not 120832", toks.len())); }
                if types.len() != toks.len() { return Err("the Hy4 token types do not match its tokens".into()); }
                if types[..120000].iter().any(|&t| t != 1) { return Err("the ordinary tokens are not where Hy4 has them: this tokenizer is not supported".into()); }
                if types[120000..].iter().any(|&t| t == 1) { return Err("the special tokens are not where Hy4 has them: this tokenizer is not supported".into()); }
                let start = toks.get(START as usize).ok_or("the Hy4 tokenizer has no start token")?;
                let s = std::str::from_utf8(start).map_err(|_| "the Hy4 start token is not UTF-8")?;
                let suffix = s.strip_prefix("<｜hy_start").and_then(|r| r.strip_suffix("｜>")).ok_or("token 120000 is not the Hy4 start token")?;
                if !suffix.starts_with(':') || suffix.len() < 2 { return Err("the Hy4 start token has no suffix".into()); }
                let check = |id: u32, want: String| -> Result<(), String> {
                    if toks.get(id as usize).map(|t| &t[..]) != Some(want.as_bytes()) { return Err(format!("token {id} is not {want}: this Hy4 tokenizer is not supported")); }
                    if types[id as usize] == 1 { return Err(format!("token {id} is not a special token: this Hy4 tokenizer is not supported")); }
                    Ok(())
                };
                check(START, format!("<｜hy_start{suffix}｜>"))?;
                check(MIDDLE, format!("<｜hy_middle{suffix}｜>"))?;
                check(PAD, format!("<｜hy_pad{suffix}｜>"))?;
                check(END, format!("<｜hy_end{suffix}｜>"))?;
                check(THINK, format!("<think{suffix}>"))?;
                check(THINK_END, format!("</think{suffix}>"))?;
                check(TOOL_CALL, format!("<tool_call{suffix}>"))?;
                check(TOOL_CALL_END, format!("</tool_call{suffix}>"))?;
                check(TOOL_CALLS, format!("<tool_calls{suffix}>"))?;
                check(TOOL_CALLS_END, format!("</tool_calls{suffix}>"))?;
                check(TOOL_RESPONSE, format!("<tool_response{suffix}>"))?;
                check(TOOL_RESPONSE_END, format!("</tool_response{suffix}>"))?;
                check(REASONING_MODE, format!("<｜reasoning_mode{suffix}｜>"))?;
                check(ARG_KEY, format!("<arg_key{suffix}>"))?;
                check(ARG_KEY_END, format!("</arg_key{suffix}>"))?;
                check(ARG_VALUE, format!("<arg_value{suffix}>"))?;
                check(ARG_VALUE_END, format!("</arg_value{suffix}>"))?;
                check(IMAGE_START, format!("<｜hy_image▁start{suffix}｜>"))?;
                check(IMAGE_END, format!("<｜hy_image▁end{suffix}｜>"))?;
                check(IMAGE_PAD, format!("<｜hy_image▁pad{suffix}｜>"))?;
                check(IMAGE_NEWLINE, format!("<｜hy_image▁newline{suffix}｜>"))?;
                check(VIDEO_START, format!("<｜hy_video▁start{suffix}｜>"))?;
                check(VIDEO_END, format!("<｜hy_video▁end{suffix}｜>"))?;
                check(VIDEO_PAD, format!("<｜hy_video▁pad{suffix}｜>"))?;
                (0..120000, Control { eos: END, think: THINK, think_end: THINK_END, calls: TOOL_CALLS })
            }
            Family::Gemma => {
                use gemma::*;
                for (id, want) in [(EOS, "<eos>"), (BEGIN, "<bos>"), (TOOL, "<|tool>"), (TOOL_END, "<tool|>"), (CALL, "<|tool_call>"), (CALL_END, "<tool_call|>"), (RESULT, "<|tool_response>"), (RESULT_END, "<tool_response|>"), (QUOTE, "<|\"|>"), (THINK_ON, "<|think|>"), (CHANNEL, "<|channel>"), (CHANNEL_END, "<channel|>"), (TURN, "<|turn>"), (TURN_END, "<turn|>"), (TURN_END + 1, "\n"), (BYTES, "<0x00>"), (BYTES + 255, "<0xFF>"), (IMG_START, "<|image>"), (IMG, "<|image|>"), (IMG_END, "<image|>")] {
                    if toks.get(id as usize).map(|t| &t[..]) != Some(want.as_bytes()) { return Err(format!("token {id} is not {want:?}: this Gemma tokenizer is not supported")); }
                }
                (TURN_END + 1..IMG_START, Control { eos: TURN_END, think: CHANNEL, think_end: CHANNEL_END, calls: CALL })
            }
        };
        if family == Family::Gemma {
            let bytes = toks.iter().enumerate().map(|(i, t)| {
                let i = i as u32;
                if (gemma::BYTES..gemma::BYTES + 256).contains(&i) { return vec![(i - gemma::BYTES) as u8]; }
                if usual.contains(&i) { String::from_utf8_lossy(t).replace(Joins::SPACE, " ").into_bytes() } else { t.clone() }
            }).collect();
            return Ok(Tokenizer { joins: Some(Joins::load(g, toks, &usual)?), family, next: false, agnes: false, c, bytes, rank: HashMap::new(), base: usual.start, usual, ascii: [0; 128] });
        }
        let base = usual.start;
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
            if !usual.contains(&(i as u32)) { bytes.push(t.clone()); continue; }
            let raw: Vec<u8> = String::from_utf8_lossy(t).chars().map(|c| back.get(&c).copied().ok_or_else(|| format!("token {i} is not byte-encoded"))).collect::<Result<_, _>>()?;
            rank.insert(raw.clone(), i as u32 - base);
            bytes.push(raw);
        }
        let mut ascii = [0; 128];
        for (i, a) in ascii.iter_mut().enumerate() { *a = class(i as u8 as char); }
        Ok(Tokenizer { joins: None, family, next: crate::is_next(g), agnes: crate::is_agnes(g), c, bytes, rank, base, usual, ascii })
    }
    /// For tests: these words, and control tokens without text.
    #[cfg(test)]
    pub fn toy(family: Family, words: &[&str]) -> Tokenizer {
        let (usual, len, c) = match family {
            Family::Muse => (muse::BEGIN, muse::IMG + 1, Control { eos: muse::END_OF_TURN, think: muse::PAD, think_end: muse::PAD, calls: muse::PAD }),
            Family::Qwen => (qwen::END_OF_TEXT, qwen::THINK_END + 1, Control { eos: qwen::END, think: qwen::THINK, think_end: qwen::THINK_END, calls: qwen::CALL }),
            _ => unimplemented!(),
        };
        let mut bytes: Vec<Vec<u8>> = words.iter().map(|w| w.as_bytes().to_vec()).collect();
        bytes.resize(len as usize, vec![]);
        Tokenizer { joins: None, family, next: false, agnes: false, c, bytes, rank: HashMap::new(), base: 0, usual: 0..usual, ascii: [0; 128] }
    }
    pub fn bytes(&self, id: u32) -> &[u8] { self.bytes.get(id as usize).map_or(&[], |b| b) }
    pub fn is_special(&self, id: u32) -> bool { !self.usual.contains(&id) }
    /// Whether the model ends its answer with this token. Gemma also stops where it waits for the results of its tool calls.
    pub fn over(&self, id: u32) -> bool { id == self.c.eos || self.family == Family::Gemma && matches!(id, gemma::EOS | gemma::RESULT) }
    /// The ordinary tokens; all others are control tokens.
    pub fn usual(&self) -> std::ops::Range<u32> { self.usual.clone() }
    pub fn len(&self) -> usize { self.bytes.len() }
    /// The token a text starts with in tests.
    pub fn first(&self) -> u32 { match self.family { Family::Tekken => BOS, Family::Qwen => qwen::START, Family::Muse => muse::BEGIN, Family::DeepSeek => deepseek::BEGIN, Family::Gemma => gemma::BEGIN, Family::Hy4 => hy4::START } }
    fn cls(&self, c: char) -> u8 { if (c as u32) < 128 { self.ascii[c as usize] } else { class(c) } }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        if let Some(j) = &self.joins { let mut out = Vec::with_capacity(text.len() / 3); j.encode(text, &mut out); return out; }
        let ch: Vec<(usize, char)> = text.char_indices().collect();
        let cs: Vec<(char, u8)> = ch.iter().map(|&(_, c)| (c, self.cls(c))).collect();
        let mut out = Vec::with_capacity(text.len() / 3);
        let (mut i, mut part) = (0, 0);
        while i < cs.len() {
            let j = match self.family { Family::Qwen => split_qwen(&cs, i), Family::DeepSeek | Family::Hy4 => split_deepseek(&cs, i, &mut part), f => split(&cs, i, f == Family::Muse, &mut part) };
            let end = if j < ch.len() { ch[j].0 } else { text.len() };
            self.bpe(&text.as_bytes()[ch[i].0..end], &mut out);
            i = j;
        }
        out
    }

    fn bpe(&self, p: &[u8], out: &mut Vec<u32>) {
        if let Some(&r) = self.rank.get(p) { out.push(r + self.base); return; }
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
        while i < n { out.push(self.rank.get(&p[i..next[i]]).map_or(0, |r| r + self.base)); i = next[i]; }
    }
}

/// End of the piece starting at `i`: the Tekken v15 pattern, alternative by alternative; `muse`: with GPT-4o's differences, which are
/// that 's 't 're 've 'm 'll 'd belong to the word before them and that long numbers are cut from the left.
fn split(s: &[(char, u8)], i: usize, muse: bool, number_end: &mut usize) -> usize {
    let n = s.len();
    let upper = |k: usize| matches!(s[k].1, 1 | 3 | 4); // Lu Lt Lm Lo M
    let lower = |k: usize| matches!(s[k].1, 2 | 3 | 4); // Ll Lm Lo M
    let letter = |k: usize| matches!(s[k].1, 1 | 2 | 3);
    let nl = |k: usize| matches!(s[k].0, '\r' | '\n');
    let ws = |k: usize| s[k].0.is_whitespace();
    let run = |mut k: usize, f: &dyn Fn(usize) -> bool| { while k < n && f(k) { k += 1; } k };
    if s[i].1 == 5 {
        // Tekken groups from the right, Muse from the left. Scan to the end of the run only once.
        if i >= *number_end { *number_end = run(i, &|k| s[k].1 == 5); }
        let all = *number_end - i;
        if muse { return i + all.min(3); }
        let r = all % 3;
        return i + if r == 0 { 3 } else { r };
    }
    let prefix = !nl(i) && !letter(i);
    let word = |k: usize| if muse { k + short(s, k) } else { k };
    for start in [if prefix { i + 1 } else { i }, i] {
        let u = run(start, &upper);
        let l = run(u, &lower);
        if l > u || (u > start && lower(u - 1)) { return word(l); }
        // [upper]*[lower]+ can also give back: "ªB" stops after the last char that is in both classes
        if let Some(k) = (start..u).rev().find(|&k| lower(k)) { return word(k + 1); }
    }
    for start in [if prefix { i + 1 } else { i }, i] {
        let u = run(start, &upper);
        if u > start { return word(run(u, &lower)); }
    }
    let start = if s[i].0 == ' ' { i + 1 } else { i };
    let j = run(start, &|k| !ws(k) && !letter(k) && s[k].1 != 5);
    if j > start { return run(j, &|k| nl(k) || s[k].0 == '/'); }
    let e = run(i, &ws);
    if let Some(k) = (i..e).rev().find(|&k| nl(k)) { return k + 1; }
    if e == n || e - i < 2 { e.max(i + 1) } else { e - 1 }
}
/// Length of 's|'t|'re|'ve|'m|'ll|'d (any case) at `i`, 0 if there is none. (?i) also matches the long s (U+017F) for s.
fn short(s: &[(char, u8)], i: usize) -> usize {
    let low = |k: usize| s.get(k).map_or('\0', |x| match x.0 { '\u{17F}' => 's', c => c.to_ascii_lowercase() });
    match (low(i), low(i + 1), low(i + 2)) { ('\'', 's' | 't' | 'm' | 'd', _) => 2, ('\'', 'r' | 'v', 'e') | ('\'', 'l', 'l') => 3, _ => 0 }
}
/// End of the piece starting at `i`, the Qwen3.5 pattern:
/// 's|'t|'re|'ve|'m|'ll|'d (any case) | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ | \p{N} | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
fn split_qwen(s: &[(char, u8)], i: usize) -> usize {
    let n = s.len();
    let letter = |k: usize| matches!(s[k].1, 1..=4); // L and M
    let nl = |k: usize| matches!(s[k].0, '\r' | '\n');
    let ws = |k: usize| s[k].0.is_whitespace();
    let run = |mut k: usize, f: &dyn Fn(usize) -> bool| { while k < n && f(k) { k += 1; } k };
    if short(s, i) > 0 { return i + short(s, i); }
    // a mark is no letter: it may stand before the letters, which then may be more marks
    if !nl(i) && !matches!(s[i].1, 1..=3 | 5) { let e = run(i + 1, &letter); if e > i + 1 { return e; } }
    if letter(i) { return run(i, &letter); }
    if s[i].1 == 5 { return i + 1; }
    let start = if s[i].0 == ' ' { i + 1 } else { i };
    let j = run(start, &|k| !ws(k) && !letter(k) && s[k].1 != 5);
    if j > start { return run(j, &nl); }
    let e = run(i, &ws);
    if let Some(k) = (i..e).rev().find(|&k| nl(k)) { return k + 1; }
    if e == n || e - i < 2 { e.max(i + 1) } else { e - 1 }
}
/// Punctuation or a symbol.
fn sign(c: char) -> bool { if c.is_ascii() { c.is_ascii_punctuation() } else { let i = SIGNS.partition_point(|r| r.0 <= c as u32); i > 0 && (c as u32) < SIGNS[i - 1].1 } }
/// End of the piece starting at `i`, DeepSeek's way: first \p{N}{1,3} is cut out, then runs of Chinese characters and kana, and what lies
/// between them is cut by itself:
/// [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+ | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+ | ?[\p{P}\p{S}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
/// `part`: where the part between such characters ends that the last piece came from; looked for once per part, not once per piece.
fn split_deepseek(s: &[(char, u8)], i: usize, part: &mut usize) -> usize {
    let far = |k: usize| matches!(s[k].0, '\u{4E00}'..='\u{9FA5}' | '\u{3040}'..='\u{30FF}');
    let run = |mut k: usize, n: usize, f: &dyn Fn(usize) -> bool| { while k < n && f(k) { k += 1; } k };
    if s[i].1 == 5 { return run(i, s.len().min(i + 3), &|k| s[k].1 == 5); }
    if far(i) { return run(i, s.len(), &far); }
    if *part <= i { *part = run(i, s.len(), &|k| s[k].1 != 5 && !far(k)); }
    let n = *part;
    let letter = |k: usize| matches!(s[k].1, 1..=4); // L and M
    let nl = |k: usize| matches!(s[k].0, '\r' | '\n');
    let ws = |k: usize| s[k].0.is_whitespace();
    let piece = |i: usize| -> Option<usize> {
        if s[i].0.is_ascii_punctuation() { let e = run(i + 1, n, &|k| s[k].0.is_ascii_alphabetic()); if e > i + 1 { return Some(e); } }
        if !nl(i) && !matches!(s[i].1, 1..=3) && !sign(s[i].0) { let e = run(i + 1, n, &letter); if e > i + 1 { return Some(e); } }
        if letter(i) { return Some(run(i, n, &letter)); }
        let start = if s[i].0 == ' ' { i + 1 } else { i };
        let j = run(start, n, &|k| sign(s[k].0));
        if j > start { return Some(run(j, n, &nl)); }
        let e = run(i, n, &ws);
        if let Some(k) = (i..e).rev().find(|&k| nl(k)) { return Some(k + 1); }
        if e == i { None } else if e == n || e - i < 2 { Some(e) } else { Some(e - 1) }
    };
    // what fits nothing stays together up to where something fits again
    piece(i).unwrap_or_else(|| (i + 1..n).find(|&k| piece(k).is_some()).unwrap_or(n))
}

#[cfg(test)]
pub(crate) fn hy4_test_gguf(suffix: &str) -> Gguf {
    use crate::gguf::{Gguf, Value};
    let mut byte_to_char = vec![String::new(); 256];
    let mut extra = 0;
    for b in 0..=255u8 {
        if matches!(b, 33..=126 | 161..=172 | 174..=255) { byte_to_char[b as usize] = (b as char).to_string(); }
        else { byte_to_char[b as usize] = char::from_u32(256 + extra).unwrap().to_string(); extra += 1; }
    }
    let mut toks: Vec<Vec<u8>> = Vec::with_capacity(120832);
    for b in 0..=255u8 { toks.push(byte_to_char[b as usize].as_bytes().to_vec()); }
    // Filler tokens start with a zero byte, so ordinary text never matches one as a whole piece.
    for i in 256..120000u32 {
        let x = i - 256;
        let b = [0u8, (x & 0xFF) as u8, ((x >> 8) & 0xFF) as u8, ((x >> 16) & 0xFF) as u8];
        let s: String = b.iter().map(|&b| byte_to_char[b as usize].as_str()).collect();
        toks.push(s.into_bytes());
    }
    for id in 120000..120832u32 { toks.push(format!("<special {id}>").into_bytes()); }
    let ctrl = |name: &str| format!("<{name}{suffix}>").into_bytes();
    let bar = |name: &str| format!("<｜{name}{suffix}｜>").into_bytes();
    let mut set = |id: u32, s: Vec<u8>| { toks[id as usize] = s; };
    set(hy4::START, bar("hy_start"));
    set(hy4::MIDDLE, bar("hy_middle"));
    set(hy4::PAD, bar("hy_pad"));
    set(hy4::END, bar("hy_end"));
    set(hy4::THINK, ctrl("think"));
    set(hy4::THINK_END, ctrl("/think"));
    set(hy4::TOOL_CALL, ctrl("tool_call"));
    set(hy4::TOOL_CALL_END, ctrl("/tool_call"));
    set(hy4::TOOL_CALLS, ctrl("tool_calls"));
    set(hy4::TOOL_CALLS_END, ctrl("/tool_calls"));
    set(hy4::TOOL_RESPONSE, ctrl("tool_response"));
    set(hy4::TOOL_RESPONSE_END, ctrl("/tool_response"));
    set(hy4::REASONING_MODE, bar("reasoning_mode"));
    set(hy4::ARG_KEY, ctrl("arg_key"));
    set(hy4::ARG_KEY_END, ctrl("/arg_key"));
    set(hy4::ARG_VALUE, ctrl("arg_value"));
    set(hy4::ARG_VALUE_END, ctrl("/arg_value"));
    set(hy4::IMAGE_START, format!("<｜hy_image▁start{suffix}｜>").into_bytes());
    set(hy4::IMAGE_END, format!("<｜hy_image▁end{suffix}｜>").into_bytes());
    set(hy4::IMAGE_PAD, format!("<｜hy_image▁pad{suffix}｜>").into_bytes());
    set(hy4::IMAGE_NEWLINE, format!("<｜hy_image▁newline{suffix}｜>").into_bytes());
    set(hy4::VIDEO_START, format!("<｜hy_video▁start{suffix}｜>").into_bytes());
    set(hy4::VIDEO_END, format!("<｜hy_video▁end{suffix}｜>").into_bytes());
    set(hy4::VIDEO_PAD, format!("<｜hy_video▁pad{suffix}｜>").into_bytes());
    let types: Vec<i64> = (0..120832).map(|i| if i < 120000 { 1 } else { 3 }).collect();
    let mut g = Gguf::listed(vec![]);
    g.meta.insert("tokenizer.ggml.pre".into(), Value::Str(b"hy_v4".to_vec()));
    g.meta.insert("tokenizer.ggml.tokens".into(), Value::Strs(toks));
    g.meta.insert("tokenizer.ggml.token_type".into(), Value::Ints(types));
    g
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn hy4_loads_and_validates() {
        for suffix in [":6124c78e", ":opensource"] {
            let tk = Tokenizer::load(&hy4_test_gguf(suffix)).unwrap();
            assert_eq!(tk.family, Family::Hy4);
            assert_eq!(tk.first(), hy4::START);
            assert_eq!(tk.usual(), 0..120000);
            assert_eq!((tk.c.eos, tk.c.think, tk.c.think_end, tk.c.calls), (hy4::END, hy4::THINK, hy4::THINK_END, hy4::TOOL_CALLS));
        }
        let mut g = hy4_test_gguf(":6124c78e");
        if let Some(Value::Strs(toks)) = g.meta.get_mut("tokenizer.ggml.tokens") { toks[hy4::THINK as usize] = b"<think:wrong>".to_vec(); }
        assert!(Tokenizer::load(&g).is_err());
        let mut g = hy4_test_gguf(":6124c78e");
        if let Some(Value::Ints(types)) = g.meta.get_mut("tokenizer.ggml.token_type") { types[5] = 2; }
        assert!(Tokenizer::load(&g).is_err());
        let mut g = hy4_test_gguf(":6124c78e");
        if let Some(Value::Ints(types)) = g.meta.get_mut("tokenizer.ggml.token_type") { types[hy4::START as usize] = 1; }
        assert!(Tokenizer::load(&g).is_err());
        let mut g = hy4_test_gguf(":6124c78e");
        if let Some(Value::Strs(toks)) = g.meta.get_mut("tokenizer.ggml.tokens") { toks.pop(); }
        if let Some(Value::Ints(types)) = g.meta.get_mut("tokenizer.ggml.token_type") { types.pop(); }
        assert!(Tokenizer::load(&g).is_err());
    }
    #[test] fn hy4_round_trip_and_pieces() {
        let tk = Tokenizer::load(&hy4_test_gguf(":6124c78e")).unwrap();
        let text = "Hello, 世界! 12345 x\n\nnext";
        let ids = tk.encode(text);
        let bytes: Vec<u8> = ids.iter().flat_map(|&i| tk.bytes(i).to_vec()).collect();
        assert_eq!(bytes, text.as_bytes());
        assert_eq!(ids, text.bytes().map(u32::from).collect::<Vec<_>>());
        let cut = |t: &str| { let s: Vec<(char, u8)> = t.chars().map(|c| (c, class(c))).collect(); let (mut i, mut part, mut out) = (0, 0, vec![]); while i < s.len() { let j = split_deepseek(&s, i, &mut part); assert_eq!(j, split_deepseek(&s, i, &mut 0)); out.push(s[i..j].iter().map(|x| x.0).collect::<String>()); i = j; } out };
        assert_eq!(cut("Hello world, it's 12345 x"), ["Hello", " world", ",", " it", "'s", " ", "123", "45", " x"]);
        assert_eq!(cut("中文字と kana。1年"), ["中文字と", " kana", "。", "1", "年"]);
        assert_eq!(cut("a.b (foo) \"bar\"!\n\nnext"), ["a", ".b", " (", "foo", ")", " \"", "bar", "\"!\n\n", "next"]);
    }
    #[test]
    fn number_groups() {
        for muse in [false, true] {
            let text = "12345 ١٢٣٤x7";
            let s: Vec<_> = text.chars().map(|c| (c, class(c))).collect();
            let (mut i, mut end, mut pieces) = (0, 0, vec![]);
            while i < s.len() {
                let j = split(&s, i, muse, &mut end);
                pieces.push(s[i..j].iter().map(|x| x.0).collect::<String>());
                i = j;
            }
            if muse { assert_eq!(pieces, ["123", "45", " ", "١٢٣", "٤", "x", "7"]); }
            else { assert_eq!(pieces, ["12", "345", " ", "١", "٢٣٤", "x", "7"]); }

            let s = vec![('7', class('7')); 32_768];
            let (mut i, mut end) = (0, 0);
            while i < s.len() {
                let n = s.len() - i;
                let width = if muse { n.min(3) } else { (n - 1) % 3 + 1 };
                assert_eq!(split(&s, i, muse, &mut end), i + width);
                assert_eq!(end, s.len());
                i += width;
            }
        }
    }

    #[test] fn deepseek_pieces() {
        let cut = |t: &str| { let s: Vec<(char, u8)> = t.chars().map(|c| (c, class(c))).collect(); let (mut i, mut part, mut out) = (0, 0, vec![]); while i < s.len() { let j = split_deepseek(&s, i, &mut part); assert_eq!(j, split_deepseek(&s, i, &mut 0)); out.push(s[i..j].iter().map(|x| x.0).collect::<String>()); i = j; } out };
        assert_eq!(cut("Hello world, it's 12345 x"), ["Hello", " world", ",", " it", "'s", " ", "123", "45", " x"]);
        assert_eq!(cut("a.b (foo) \"bar\"!\n\nnext"), ["a", ".b", " (", "foo", ")", " \"", "bar", "\"!\n\n", "next"]);
        assert_eq!(cut("  two   three  \n \n    x"), [" ", " two", "  ", " three", "  \n \n", "   ", " x"]);
        assert_eq!(cut("end  "), ["end", "  "]);
        assert_eq!(cut("n  7"), ["n", "  ", "7"]); // the digit is cut out first: nothing follows the spaces
        assert_eq!(cut("中文字と kana。1年"), ["中文字と", " kana", "。", "1", "年"]);
        assert_eq!(cut("\u{1}\u{2}?"), ["\u{1}\u{2}", "?"]);
        assert_eq!(cut("\u{1}\u{2}ab"), ["\u{1}", "\u{2}ab"]);
        assert_eq!(cut("€5 – ok"), ["€", "5", " –", " ok"]);
        let t = std::time::Instant::now(); // a long text without digits, once cut in quadratic time
        let s: Vec<(char, u8)> = "word ".repeat(200_000).chars().map(|c| (c, class(c))).collect();
        let (mut i, mut part, mut k) = (0, 0, 0);
        while i < s.len() { i = split_deepseek(&s, i, &mut part); k += 1; }
        assert_eq!(k, 200_001);
        assert!(t.elapsed().as_secs() < 5);
    }
}
