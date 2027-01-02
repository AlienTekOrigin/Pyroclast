// Hy4.1 flash's Engram tables: four modules, sixteen columns of 96 numbers each, in the F8 table of the second shard.
// Row ids come from the last three tokens mapped through the word map; missing history and dead tokens use the pad word.
#![allow(dead_code)]
use super::model::{ENGRAM_COLS, ENGRAM_HEADS, ENGRAM_LAYERS, ENGRAM_MODULES, ENGRAM_NGRAM, ENGRAM_ROW, VOCAB};
use crate::gguf::{Gguf, Value};

pub struct Table {
    words: Vec<u32>,
    pad: u64,
    mult: [[u64; ENGRAM_NGRAM]; ENGRAM_MODULES],
    size: [[u64; ENGRAM_COLS]; ENGRAM_MODULES],
    from: [[u64; ENGRAM_COLS]; ENGRAM_MODULES],
    pub rows: usize,
}

impl Table {
    pub fn load(g: &Gguf) -> Result<Table, String> {
        let list = |k: &str, n: usize| match g.meta.get(&format!("hy_v4_flash.{k}")) {
            Some(Value::Ints(v)) if v.len() == n && v.iter().all(|&x| x >= 0) => Ok(v.iter().map(|&x| x as u64).collect::<Vec<u64>>()),
            _ => Err(format!("the model file has no usable hy_v4_flash.{k}")),
        };
        for (k, want) in [("ple.ngram_size", ENGRAM_NGRAM as i64), ("ple.heads_per_ngram", ENGRAM_HEADS as i64), ("embedding_length_per_layer_input", ENGRAM_ROW as i64)] {
            if g.int(&format!("hy_v4_flash.{k}")) != Some(want) { return Err(format!("hy_v4_flash.{k} is not {want}: this word table is not supported")); }
        }
        match g.meta.get("hy_v4_flash.ple.layers") {
            Some(Value::Ints(v)) if v.len() == ENGRAM_MODULES && v.iter().zip(ENGRAM_LAYERS.iter()).all(|(&x, &y)| x == y as i64) => {}
            _ => return Err("hy_v4_flash.ple.layers is not [1, 11, 21, 31]".into()),
        }
        let words = list("engram.token_map", VOCAB)?;
        if words.iter().any(|&w| w > u32::MAX as u64) { return Err("hy_v4_flash.engram.token_map has a word id that is too large".into()); }
        let pad_id = g.int("hy_v4_flash.engram.pad_token_id").and_then(|x| usize::try_from(x).ok()).ok_or("hy_v4_flash.engram.pad_token_id is missing")?;
        let pad = words.get(pad_id).copied().ok_or("hy_v4_flash.engram.pad_token_id is outside the token map")?;
        let mult = list("ple.layer_multipliers", ENGRAM_MODULES * ENGRAM_NGRAM)?;
        let sizes = list("ple.head_vocab_sizes", ENGRAM_MODULES * ENGRAM_COLS)?;
        let from = list("ple.head_offsets", ENGRAM_MODULES * ENGRAM_COLS)?;
        Table::new(words.into_iter().map(|w| w as u32).collect(), pad, &mult, &sizes, &from)
    }

    pub(crate) fn new(words: Vec<u32>, pad: u64, mult: &[u64], size: &[u64], from: &[u64]) -> Result<Table, String> {
        if mult.len() != ENGRAM_MODULES * ENGRAM_NGRAM || size.len() != ENGRAM_MODULES * ENGRAM_COLS || from.len() != size.len() || words.is_empty() {
            return Err("the word table's arrays have the wrong lengths".into());
        }
        if pad > u32::MAX as u64 { return Err("the pad word is too large".into()); }
        let mut rows = 0u64;
        for i in 0..size.len() {
            let (s, f) = (size[i], from[i]);
            if s < 2 || f > i32::MAX as u64 || s > i32::MAX as u64 - f { return Err(format!("engram head {i}: bucket range out of range")); }
            rows = rows.max(f + s);
        }
        Ok(Table {
            words, pad,
            mult: std::array::from_fn(|m| std::array::from_fn(|i| mult[m * ENGRAM_NGRAM + i])),
            size: std::array::from_fn(|m| std::array::from_fn(|i| size[m * ENGRAM_COLS + i])),
            from: std::array::from_fn(|m| std::array::from_fn(|i| from[m * ENGRAM_COLS + i])),
            rows: rows as usize,
        })
    }

    pub fn word(&self, token: u32) -> Option<u32> { self.words.get(token as usize).copied() }
    pub fn pad_word(&self) -> u64 { self.pad }

    /// The word for a token in the history. A picture's tokens (bit 31 set) all count as the one that stands for them in the text.
    fn past_word(&self, token: u32) -> Option<u32> { self.word(if token >> 31 == 1 { crate::tok::hy4::IMAGE_PAD } else { token }) }

    /// Row ids and valid flags for one module. `near[0]` is the current token, then the two before it; None marks missing
    /// history or a dead token. A current token that is dead or part of a picture clears every valid flag.
    pub fn hash(&self, module: usize, near: [Option<u32>; ENGRAM_NGRAM]) -> ([u32; ENGRAM_COLS], [f32; ENGRAM_COLS]) {
        let cur = near[0].and_then(|t| self.word(t));
        let dead = cur.is_none();
        let mut toks = [0u64; ENGRAM_NGRAM];
        toks[0] = if dead { self.pad } else { cur.unwrap() as u64 };
        for s in 1..ENGRAM_NGRAM {
            toks[s] = near[s].and_then(|t| self.past_word(t)).map_or(self.pad, |w| w as u64);
        }
        let mut rolling = toks[0].wrapping_mul(self.mult[module][0]);
        let mut ids = [0u32; ENGRAM_COLS];
        let mut valid = [0f32; ENGRAM_COLS];
        for o in 1..ENGRAM_NGRAM {
            rolling ^= toks[o].wrapping_mul(self.mult[module][o]);
            for h in 0..ENGRAM_HEADS {
                let c = (o - 1) * ENGRAM_HEADS + h;
                ids[c] = (rolling % self.size[module][c] + self.from[module][c]) as u32;
                valid[c] = if dead { 0.0 } else { 1.0 };
            }
        }
        (ids, valid)
    }

    /// All four modules' rows for one token, with the shared validity mask.
    pub fn all(&self, near: [Option<u32>; ENGRAM_NGRAM]) -> ([[u32; ENGRAM_COLS]; ENGRAM_MODULES], [f32; ENGRAM_COLS]) {
        let mut ids = [[0u32; ENGRAM_COLS]; ENGRAM_MODULES];
        let (first, valid) = self.hash(0, near);
        ids[0] = first;
        for m in 1..ENGRAM_MODULES { ids[m] = self.hash(m, near).0; }
        (ids, valid)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Gguf;

    const MULT: [u64; 12] = [
        81853575799317, 39690085502883, 24229915018165, 19457948045719, 44729556510419, 84779352922315,
        72974230057307, 21530602121221, 55998057243097, 29128509562787, 16745155128523, 22474588302733,
    ];
    const SIZES: [u64; 64] = [
        10312007, 10312021, 10312039, 10312069, 10312091, 10312121, 10312123, 10312147, 10312177, 10312187,
        10312207, 10312213, 10312229, 10312241, 10312249, 10312259, 10312277, 10312283, 10312301, 10312343,
        10312373, 10312397, 10312409, 10312453, 10312457, 10312483, 10312507, 10312513, 10312531, 10312543,
        10312567, 10312571, 10312613, 10312619, 10312633, 10312657, 10312681, 10312699, 10312723, 10312747,
        10312759, 10312789, 10312811, 10312823, 10312867, 10312873, 10312889, 10312903, 10312909, 10312919,
        10312927, 10312957, 10312979, 10313011, 10313021, 10313057, 10313063, 10313117, 10313123, 10313129,
        10313161, 10313179, 10313189, 10313201,
    ];
    fn offsets() -> Vec<u64> { SIZES.iter().scan(0u64, |at, &s| { let o = *at; *at += s; Some(o) }).collect() }
    fn table() -> Table {
        let mut words = vec![0u32; VOCAB];
        words[100] = 74;
        words[101] = 75;
        words[102] = 76;
        words[120002] = 91804;
        Table::new(words, 91804, &MULT, &SIZES, &offsets()).unwrap()
    }

    #[test] fn hash_matches_llama_cpp() {
        let t = table();
        assert_eq!(t.rows, 660_006_416);
        let (ids, valid) = t.hash(0, [Some(100), Some(101), Some(102)]);
        assert_eq!(ids, [6422015, 14438942, 30686433, 40697413, 44695602, 54963392, 69402676, 77731500, 86319700, 96635573, 106995832, 119395480, 131860670, 136076236, 152647124, 163060705]);
        assert_eq!(valid, [1.0; 16]);
        let (ids, valid) = t.hash(0, [Some(100), None, Some(102)]);
        assert_eq!(ids, [10282209, 13548418, 22734165, 32340492, 45547941, 58837054, 66726150, 79634576, 89802262, 95753154, 107565264, 116447913, 131557527, 138920754, 149305444, 163290532]);
        assert_eq!(valid, [1.0; 16]);
        let (ids, _) = t.hash(1, [Some(100), Some(101), Some(102)]);
        assert_eq!(ids, [169337124, 183461185, 194913655, 201111317, 210043354, 225490242, 233230810, 237648197, 255714361, 260009126, 268809596, 286489952, 298308526, 302773009, 311757031, 323574075]);
    }
    #[test] fn all_equals_four_hash_calls() {
        let t = table();
        for near in [[Some(100), Some(101), Some(102)], [Some(100), None, Some(102)], [None, Some(101), Some(102)], [Some(100), Some(101), None], [Some(120999), Some(101), Some(102)]] {
            let (ids, valid) = t.all(near);
            for m in 0..ENGRAM_MODULES {
                let (want, v) = t.hash(m, near);
                assert_eq!(ids[m], want, "module {m}");
                assert_eq!(v, valid, "module {m}");
            }
        }
    }
    #[test] fn padding_and_dead_tokens() {
        let t = table();
        let dead = [575231, 18754720, 28315704, 39426841, 50712375, 55379676, 66399554, 77728066, 88270360, 96553618, 103951119, 118223476, 133029258, 142092346, 145689158, 162902613];
        let (ids, valid) = t.hash(0, [None, Some(101), Some(102)]);
        assert_eq!(ids, dead);
        assert_eq!(valid, [0.0; 16]);
        // Out-of-vocabulary and embedding positions are dead as well.
        let (ids, valid) = t.hash(0, [Some(120999), Some(101), Some(102)]);
        assert_eq!((ids, valid), (dead, [0.0; 16]));
        let (ids, valid) = t.hash(0, [Some(VOCAB as u32), Some(101), Some(102)]);
        assert_eq!((ids, valid), (dead, [0.0; 16]));
        // A dead token in the history becomes the pad word.
        let (ids, valid) = t.hash(0, [Some(100), Some(120999), Some(102)]);
        assert_eq!(ids, t.hash(0, [Some(100), None, Some(102)]).0);
        assert_eq!(valid, [1.0; 16]);
        // Behind a picture its stand-in counts; on the picture itself the table adds nothing.
        let (ids, valid) = t.hash(0, [Some(100), Some(1 << 31 | 7), Some(1 << 31 | 8)]);
        assert_eq!(ids, t.hash(0, [Some(100), Some(crate::tok::hy4::IMAGE_PAD), Some(crate::tok::hy4::IMAGE_PAD)]).0);
        assert_eq!(valid, [1.0; 16]);
        assert_eq!(t.hash(0, [Some(1 << 31 | 7), Some(101), Some(102)]).1, [0.0; 16]);
    }
    #[test] fn load_reads_the_metadata() {
        let mut g = Gguf::listed(vec![]);
        let key = |k: &str| format!("hy_v4_flash.{k}");
        g.meta.insert(key("ple.layers").into(), Value::Ints(ENGRAM_LAYERS.iter().map(|&x| x as i64).collect()));
        g.meta.insert(key("ple.ngram_size").into(), Value::Int(ENGRAM_NGRAM as i64));
        g.meta.insert(key("ple.heads_per_ngram").into(), Value::Int(ENGRAM_HEADS as i64));
        g.meta.insert(key("embedding_length_per_layer_input").into(), Value::Int(ENGRAM_ROW as i64));
        g.meta.insert(key("ple.layer_multipliers").into(), Value::Ints(MULT.iter().map(|&x| x as i64).collect()));
        g.meta.insert(key("ple.head_vocab_sizes").into(), Value::Ints(SIZES.iter().map(|&x| x as i64).collect()));
        g.meta.insert(key("ple.head_offsets").into(), Value::Ints(offsets().iter().map(|&x| x as i64).collect()));
        let mut words = vec![0i64; VOCAB];
        words[100] = 74; words[101] = 75; words[102] = 76; words[120002] = 91804;
        g.meta.insert(key("engram.token_map").into(), Value::Ints(words));
        g.meta.insert(key("engram.pad_token_id").into(), Value::Int(120002));
        let t = Table::load(&g).unwrap();
        assert_eq!(t.rows, 660_006_416);
        assert_eq!(t.hash(0, [Some(100), Some(101), Some(102)]).0, table().hash(0, [Some(100), Some(101), Some(102)]).0);
        assert_eq!(t.all([Some(100), Some(101), Some(102)]).0.len(), 4);
        assert_eq!(t.pad_word(), 91804);
    }
    #[test] fn rejects_bad_metadata() {
        let mut g = Gguf::listed(vec![]);
        assert!(Table::load(&g).is_err());
        g.meta.insert("hy_v4_flash.ple.ngram_size".into(), Value::Int(3));
        assert!(Table::load(&g).is_err());
    }
}
