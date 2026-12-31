// What the programs around an engine see of it, whichever model it runs.
use crate::grammar::Rules;
use crate::picture::{EyesMemory, Picture};
use std::path::{Path, PathBuf};
use std::sync::{atomic::AtomicBool, Arc};

/// Live prefill progress: (cached prefix, processed tokens).
/// Hears of a prompt that is being read: tokens known from before, tokens known by now, and whether those are really read (true) or
/// estimated from the layers that are done (false).
pub type ProgressCallback = Box<dyn FnMut(usize, usize, bool) + Send>;

#[derive(Default, Clone, Copy)]
pub struct Stats { pub lookups: u64, pub cold: u64, pub reads: u64, pub swaps: u64, pub cpu_us: u64, pub passes: u64, pub guesses: u64, pub right: u64, /// experts read from the SSD while writing, and how long the GPU waited for them
    pub ssd: u64, pub ssd_us: u64 }

#[derive(Clone, Copy, Debug)]
pub struct Sampling { pub temp: f32, pub top_p: f32, pub min_p: f32, pub top_k: i32, pub seed: u64, pub penalty: Penalty }
/// `repeat` divides the score of every token among the last `window` ones, the question included; `frequency` (times how often)
/// and `presence` are subtracted for tokens of the answer.
#[derive(Clone, Copy, Debug)]
pub struct Penalty { pub repeat: f32, pub window: usize, pub frequency: f32, pub presence: f32 }
impl Default for Penalty { fn default() -> Penalty { Penalty { repeat: 1.0, window: 64, frequency: 0.0, presence: 0.0 } } }

/// How keys and values are kept (--kv): as f16, which is exact, or in fewer bits for more context (Qwen4 and Muse;
/// see src/qwen4/kvq.rs and src/muse/kvq.rs).
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub enum Kv { #[default] F16, Nvfp4, Q4, Int8, K6v4 }
impl Kv {
    pub fn parse(s: &str) -> Result<Kv, String> {
        match s.to_ascii_lowercase().as_str() { "f16" => Ok(Kv::F16), "nvfp4" => Ok(Kv::Nvfp4), "q4_0" | "q4" => Ok(Kv::Q4), "int8" | "i8" => Ok(Kv::Int8), "k6v4" => Ok(Kv::K6v4), _ => Err(format!("--kv: '{s}' is none of f16, int8, k6v4, nvfp4, q4_0")) }
    }
    /// Bits of an element of a key or value, scales apart.
    pub fn bits(self) -> &'static str { match self { Kv::F16 => "16", Kv::Int8 => "8", Kv::K6v4 => "6 and 4", _ => "4" } }
    pub fn name(self) -> &'static str { match self { Kv::F16 => "f16", Kv::Nvfp4 => "nvfp4", Kv::Q4 => "q4_0", Kv::Int8 => "int8", Kv::K6v4 => "k6v4" } }
}
/// `ram`: bytes of RAM the engine may still take, if known.
/// `ssd`: whether the rarest experts may stay on the SSD: only if there is no other way (None), rather than a short context, or never.
/// `repack`: whether SSD experts (Flash-Next 4-bit files) are repacked once into a cache in `~/.cache/pyroclast`, so a fetch is
/// a read, not a conversion; off (the default) skips the cache, auto uses it whenever there are experts on the SSD.
/// `cpu_pace`: how much longer than on the PC of the estimates (`COST`) the processor takes to read an expert, and to calculate with it;
/// None: the engine measures it. `cpu_times`: what it measured, microseconds per expert with 1 token and with 32 tokens;
/// None: use `COST` scaled by `cpu_pace` (fixed `--prefill-cpu-cost*` or no reference times).
pub struct Options { pub ssd: Option<bool>, pub repack: bool, pub cpu_pace: Option<(f64, f64)>, pub cpu_times: Option<(f64, f64)>, pub prefill_cpu_cost: f64, pub prefill_cpu_cost_1k: Option<f64>, pub ram: Option<usize>, pub eyes_memory: EyesMemory, pub chunk: usize, /// whether --chunk was given
    pub chunk_asked: bool, pub reserve: f64, pub card: usize, pub threads: usize, pub ctx: usize, /// whether --ctx was given
    pub ctx_asked: bool, pub swaps: usize, pub belt: Option<usize>, pub checkpoints: usize, pub park: usize, pub kv: Kv, pub guess: usize, pub copy: usize, pub bar: f32, pub memory: f32, pub profile: Option<std::path::PathBuf>, pub kv_spill: usize, pub kv_window: usize, /// chats at once
    pub slots: usize }

/// With short chunks, CPU computation can overlap transfers of missing experts.
/// Scale the estimate by the number of new tokens, capped at the fixed cost.
pub fn prefill_cost(fixed: f64, per_1k: Option<f64>, tokens: usize) -> f64 {
    match per_1k {
        Some(cost) => fixed.min(cost * (tokens.max(1024) as f64 / 1024.0)),
        None => fixed,
    }
}

/// The folder for caches that outlast a run: `~/.cache/pyroclast` on Unix (`$XDG_CACHE_HOME/pyroclast` when that is set to
/// an absolute path), and `%USERPROFILE%\.cache\pyroclast` on Windows (which has no `HOME`; `HOME` is the fallback there,
/// for shells that set it).
pub fn cache_root() -> Option<PathBuf> { cache_root_in(cfg!(windows), |k| std::env::var_os(k)) }
fn cache_root_in(windows: bool, var: impl Fn(&str) -> Option<std::ffi::OsString>) -> Option<PathBuf> {
    let get = |k: &str| var(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    if windows { return get("USERPROFILE").or_else(|| get("HOME")).map(|h| h.join(".cache").join("pyroclast")); }
    // The XDG base directory spec: only an absolute path counts; anything else is ignored.
    if let Some(x) = get("XDG_CACHE_HOME").filter(|p| p.is_absolute()) { return Some(x.join("pyroclast")); }
    get("HOME").map(|h| h.join(".cache").join("pyroclast"))
}

#[test]
fn cache_root_finds_home_on_both_systems() {
    use std::ffi::OsString;
    let env = |pairs: &[(&str, &str)]| { let pairs: Vec<(String, String)> = pairs.iter().map(|&(k, v)| (k.into(), v.into())).collect(); move |k: &str| pairs.iter().find(|(n, _)| n == k).map(|(_, v)| OsString::from(v)) };
    assert_eq!(cache_root_in(false, env(&[("HOME", "/home/u")])), Some(PathBuf::from("/home/u/.cache/pyroclast")));
    assert_eq!(cache_root_in(false, env(&[])), None);
    // XDG_CACHE_HOME wins on Unix if it is absolute; relative or empty values are ignored
    assert_eq!(cache_root_in(false, env(&[("XDG_CACHE_HOME", "/var/cache/u"), ("HOME", "/home/u")])), Some(PathBuf::from("/var/cache/u/pyroclast")));
    assert_eq!(cache_root_in(false, env(&[("XDG_CACHE_HOME", "rel/cache"), ("HOME", "/home/u")])), Some(PathBuf::from("/home/u/.cache/pyroclast")));
    assert_eq!(cache_root_in(false, env(&[("XDG_CACHE_HOME", ""), ("HOME", "/home/u")])), Some(PathBuf::from("/home/u/.cache/pyroclast")));
    // Windows: USERPROFILE is the home; HOME is only a fallback, and XDG_CACHE_HOME is not consulted
    assert_eq!(cache_root_in(true, env(&[("USERPROFILE", "C:/Users/u")])), Some(PathBuf::from("C:/Users/u/.cache/pyroclast")));
    assert_eq!(cache_root_in(true, env(&[("USERPROFILE", ""), ("HOME", "C:/Users/u")])), Some(PathBuf::from("C:/Users/u/.cache/pyroclast")));
    assert_eq!(cache_root_in(true, env(&[("XDG_CACHE_HOME", "C:/xdg")])), None);
    assert_eq!(cache_root_in(true, env(&[])), None);
}

#[test]
fn prefill_cost_limits() {
    for size in [1, 512, 1024, 1536, 4096, 16384] {
        assert_eq!(prefill_cost(64.0, None, size), 64.0);
    }
    for (size, want) in [(1, 4.0), (512, 4.0), (1024, 4.0), (1536, 6.0),
                         (4096, 16.0), (16384, 64.0), (32768, 64.0)] {
        assert_eq!(prefill_cost(64.0, Some(4.0), size), want);
    }
    assert_eq!(prefill_cost(1.0, Some(4.0), 512), 1.0);
}

/// A chat as the engines hand it out for a file (keep.rs). `marks`: where it can go on from: the position, whether others are likely to branch
/// off there, and a number of the engine's own. `bytes`: how many follow.
#[derive(Clone, Default, PartialEq, Debug)]
pub struct Head { pub tokens: Vec<u32>, pub marks: Vec<(usize, bool, usize)>, pub bytes: usize }
impl Head {
    /// How many tokens of `ids` it can spare a reader.
    pub fn keeps(&self, ids: &[u32]) -> usize {
        let same = self.tokens.iter().zip(ids).take_while(|(a, b)| a == b).count().min(ids.len().saturating_sub(1));
        if same == self.tokens.len() { same } else { self.marks.iter().map(|m| m.0).filter(|&p| p <= same).max().unwrap_or(0) }
    }
}
/// First the head comes, then the bytes in as many pieces as the engine likes.
pub enum Part<'a> { Head(&'a Head), Bytes(&'a [u8]) }

/// One of several answers that are being written: its slot, its rules, who gets the tokens (false: stop), and whether it is over.
pub struct Pen<'a> { pub slot: usize, pub rules: Option<&'a mut Rules>, pub f: &'a mut dyn FnMut(u32) -> bool, pub over: bool }
/// How an answer was written. A pass for several chats counts for each of them, and so do the experts it looked up.
#[derive(Default, Clone, Copy)]
pub struct Told { pub passes: u64, pub guesses: u64, pub right: u64, pub lookups: u64, pub cold: u64, /// why it had to be broken off
    pub fault: Option<&'static str> }

/// One model on one GPU, with one conversation at a time or, with --slots, several. src/engine.rs implements it once per model.
pub trait Engine: Send {
    fn prepare(&mut self, ids: &[u32]) -> Result<(usize, usize), String>;
    fn generate(&mut self, first: u32, max: usize, sp: &Sampling, rules: Option<&mut Rules>, f: &mut dyn FnMut(u32) -> bool);
    fn feed(&mut self, ids: &[u32], n: usize, logits: Option<&mut dyn FnMut(&[f32])>);
    fn prefill(&mut self, ids: &[u32]);
    fn prefill_logits(&mut self, ids: &[u32], from: usize, f: &mut dyn FnMut(&[f32]));
    fn reset(&mut self);
    fn switch_to(&mut self, ids: &[u32]) -> bool;
    fn split_at(&mut self, pos: usize);
    /// The next prompt's last `n` tokens will be missing when the chat goes on: `prepare` keeps its checkpoint before them.
    fn passing(&mut self, _n: usize) {}
    /// Values per token between the layers: what a picture reader has to put out.
    fn width(&self) -> usize;
    fn open_eyes(&mut self, file: Option<&Path>, pictures: &[(usize, Arc<Picture>)]) -> Result<(), String>;
    fn set_pictures(&mut self, p: Vec<(usize, Arc<Picture>)>);
    fn set_cancel(&mut self, c: Arc<AtomicBool>);
    fn set_progress(&mut self, _: Option<ProgressCallback>) {}
    /// Ordinary tokens, the ones repetition penalties apply to.
    fn set_usual(&mut self, usual: std::ops::Range<u32>);
    fn set_memory(&mut self, tokens: f32);
    /// Text the next answer may copy, besides the chat itself (source.rs): only for guesses.
    fn sources(&mut self, all: Vec<Vec<u32>>);
    fn tokens(&self) -> &[u32];
    fn opt(&mut self) -> &mut Options;
    /// Seconds of reading: waiting for routing, planning, CPU, -, the end, in all.
    fn times(&mut self) -> &mut [f64; 6];
    fn stats(&self) -> Stats;
    fn trust(&self) -> String;
    fn pcie(&self) -> f64;
    fn max_ctx(&self) -> usize;
    fn vram_bytes(&self) -> usize;
    fn vram_experts(&self) -> usize;
    fn all_experts(&self) -> usize;
    /// Expert look-ups per token.
    fn lookups(&self) -> usize;
    /// Most tokens in one decode pass.
    fn widest(&self) -> usize;
    fn verify_indexer(&mut self) -> Result<String, String>;
    /// With several chats: does a token get the same bits in a pass with other chats as alone? Empty: `chats-test` answers that.
    fn verify_chats(&mut self) -> Result<String, String> { Ok(String::new()) }
    fn verify_faults(&mut self, _ids: &[u32]) -> Result<String, String> { Ok(String::new()) }
    /// Why the answer of the last `generate` had to be broken off, if it was.
    fn fault(&mut self) -> Option<&'static str> { None }
    fn verify_sampler(&mut self) -> Result<String, String>;
    fn verify_experts(&mut self) -> Result<String, String>;
    fn profile(&mut self);
    fn timeline(&mut self);
    fn share_test(&mut self) -> Result<String, String> { Err("this model keeps no experts in RAM".into()) }
    // ---- chats for the SSD (keep.rs). No pass may be on its way.
    /// What the bytes of a chat depend on besides the model's files.
    fn shape(&self) -> String;
    /// The tokens of all chats it has: those of the slots, then those set aside in RAM.
    fn known(&self) -> Vec<&[u32]>;
    /// How many tokens of `ids` it need not read.
    fn knows(&self, ids: &[u32]) -> usize;
    /// Hands out chat `i` of `known`, bit for bit. `out` says whether to go on; the result, whether it did to the end.
    fn hand_out(&mut self, i: usize, out: &mut dyn FnMut(Part) -> bool) -> Result<bool, String>;
    /// Puts a chat beside those set aside in RAM, where `switch_to` and `seat` find it. `read` fills what it is given.
    fn take_in(&mut self, h: Head, read: &mut dyn FnMut(&mut [u8]) -> Result<(), String>) -> Result<(), String>;
    // ---- several chats at once: only for engines whose `slots` is more than 1. `busy`: the slots that read or write, the oldest first.
    fn slots(&self) -> usize { 1 }
    /// While this is set, `write` returns after the next pass.
    fn set_pause(&mut self, _: Arc<AtomicBool>) {}
    /// Finds a slot for a prompt and makes it the present one; with whatever is known of the prompt already. None: there is no room now.
    /// The second value: whether a chat came back from RAM.
    fn seat(&mut self, _ids: &[u32], _pictures: &[(usize, Arc<Picture>)], _busy: &[usize]) -> Option<(usize, bool)> { None }
    /// The busy slots that can go on now. If their contexts have outgrown the VRAM, the newest wait in RAM.
    fn settle(&mut self, _busy: &[usize]) -> Vec<usize> { vec![] }
    fn select(&mut self, _slot: usize) {}
    /// `prepare` for the present slot, but at most about `most` tokens: (tokens known already, tokens read, whether that was all).
    fn read(&mut self, _ids: &[u32], _most: usize) -> Result<(usize, usize, bool), String> { unreachable!() }
    fn begin(&mut self, _first: u32, _max: usize, _sp: &Sampling) {}
    /// Goes on with these answers, until one is over or `pause` is set, or for a while.
    fn write(&mut self, _pens: &mut [Pen]) {}
    /// The slot is free again.
    fn finish(&mut self, _slot: usize) -> Told { Told::default() }
}
