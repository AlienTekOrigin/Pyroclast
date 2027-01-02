// Pyroclast: a from-scratch inference engine for NemoChonk Nano 95B, Qwen4 35B-A3B and Muse Glimmer 1.5 30B on one Radeon (RDNA 2, 3 or 4) and a Ryzen.
mod cpu;
#[allow(dead_code)] // not wired in yet
mod deepseek;
mod fetch;
mod gemma;
mod hy4;
mod gguf;
mod grammar;
mod habit;
mod health;
mod hip;
mod takes;
mod json;
mod keep;
mod key;
mod logging;
mod manage;
mod mem;
mod muse;
mod nemochonk;
mod picture;
mod pins;
mod probe;
mod prompt;
mod qwen4;
mod flash;
mod agnes;
mod responses;
mod rows;
mod run;
mod server;
mod signs;
mod source;
mod store;
mod tok;
mod ui;
mod unicode;
mod win;

use run::{Engine, Options, Penalty, Sampling, Stats};
use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

/// From Cargo.toml. CHANGELOG.md says what each version brought.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
const USAGE: &str = "Pyroclast - NemoChonk Nano 95B, Qwen4 35B-A3B, Muse Glimmer 1.5 30B or Gemma 4 (31B, 26B-A4B) on this PC, with one Radeon (RDNA 2, 3 or 4)

  pyroclast serve [--port 8083,8082] [--park 8]                      OpenAI-compatible server (--park: GiB of RAM for conversations set aside)
                 [--slots 1]                                        chats at once; more requests than that wait in line
                  [--turns reading|even|writing]                     with --slots, who comes first while a long prompt is read
                  [--keep-chats GIB] [--keep-idle SEC]               long chats stay on the SSD, in the folder saved-chats, and outlast a restart (idle default 10 s)
                  [--learn on|off]                                   with experts on the SSD: note which ones the chats use, for the next start
                  [--slot-save-path DIR]                             POST /slots/0?action=save|restore with {\"filename\":\"chat1.bin\"}
                  [--system-append FILE]                             adds the text of FILE to every request's system message
                  [--tailscale on|off]                               discover this machine's Tailscale Serve name (default off)
                  [--hosts NAME,NAME]                                names under which a proxy on this PC is reached
                  [--bind ADDR]                                      the address that answers (default 127.0.0.1, only for this PC; 0.0.0.0 for every device that reaches it)
                  [--lan on|off]                                     other devices in this PC's network may use it too (default off); the page can switch it while a model runs
                  [--progress SEC]                                   print the speed every SEC seconds while reading and writing (default 0: only at the end)
                  [--ui]                                             also serves the page in the browser, on the same address and port: http://ADDR:PORT
                  [--router]                                         with --ui: no model at the start; every request names one, which is loaded when it is needed
                  [--unload-after MIN]                               with --ui: unloads the model after so many minutes without a request; the next one loads it again
                  [--api-key KEY]                                    only who knows this key may use the API and that page (also as PYROCLAST_API_KEY; default: nobody is asked)
                  [--lan-bind ADDR] [--lan-port N]                   LAN interface (or 0.0.0.0 for all) and port; default all, first server port
  pyroclast health [--bind ADDR] [--port N]                       check the server's /health endpoint
  pyroclast                                                          starts the page in the background, opens the browser and returns to the terminal
  pyroclast ui [--port 8090] [--browser off] [--models DIR]           a page in the browser, in the foreground: start and stop models, settings, chat
  pyroclast start [NAME] [--model MODEL] [options]                    server in the background: settings.json, logs and run/server.json in the data folder
  pyroclast stop                                                      stop the background server and page
  pyroclast status                                                    what is running (page and engine), with version, data folder and HIP runtime
  pyroclast restart [NAME] [--model MODEL] [options]                   start again with the last model and options, or the background page
  pyroclast update [--check] [--version TAG]                           update a managed installation from GitHub releases
  pyroclast chat TEXT [--file DOCUMENT] [--picture FILE] [--system TEXT] [--effort none|low|high|max]   one answer, printed as it is written
  pyroclast bench [--pp 4096] [--tg 256] [--rounds 3]                speed of reading and writing
  pyroclast logits --ids FILE --from N --out FILE [--mode decode|prefill]   raw logits of both paths
  pyroclast check [--at 60,3000] [--n 12] [--text FILE]               do both paths give the same answers?
  pyroclast same [--at 900,5000] [--n 200]                           does guessing ahead leave the text unchanged?
  pyroclast tune --set bar|memory|swaps|guess --to 0.2,0.3           writing speed in chats for several settings
  pyroclast profile                                                  time of every decode kernel
  pyroclast tokens TEXT | --file FILE                                token ids
  pyroclast see FILE [--out FILE]                                    reads one picture with the picture reader alone
  pyroclast probe                                                    hardware checks, no model needed
  pyroclast --version                                                which version this is

Common: --model nemochonk|qwen4|muse|gemma-31b-qat|gemma-26b-qat|DIR  --ple FILE (Qwen4, DeepSeek, Hy4: n-gram table from a separate GGUF)  --parts DIR (where parts of a split model lie that are not beside the others; several folders as in PATH)  --lora FILE (Muse: GGUF LoRA adapter)  --lora-scale F (default 1; 0 = off)  --ctx N (longest chat in tokens; without it what the model was made for, if it fits)  --chunk 16384  --reserve GIB (VRAM that Pyroclast's own buffers leave; the driver and other programs take theirs from it)  --keep-free MIB (instead of --reserve: VRAM that stays really free)  --swaps 16 (8-bit Qwen4: 32, Hy4: 1024)  --guess N (most tokens guessed per pass: 5 for Qwen and Flash-Next, 15 for Gemma 31B, otherwise 3; 0 = off)  --draft DIR|on|off (draft head or draft model; Hy4: on loads nextn, dfly-*.gguf is used automatically)
        --gpu N (which graphics card, if there are several)  --card GIB (use no more VRAM than a card of this size has)  --ram GIB (use no more RAM than this)
        --ssd auto|on|off (whether the rarest experts may stay on the SSD: if they fit nowhere else, for a longer context too, or never)
        --table auto|ram|disk (Qwen4: whether its word table for the layers lies in RAM or stays on the SSD)
        --eyes-memory auto|ram|file (picture reader in RAM by default; file streams it from the GGUF when RAM is short)
        --threads N (default: the processor's cores, at most 16; more only if there are more cores)  --simd avx2|avx512 (default: the best the processor has)
Prefill: --prefill-cpu-cost 1  [--prefill-cpu-cost-1k N]            CPU cost relative to the model estimate
        --kv f16|int8|nvfp4|q4_0 (Qwen4: keys and values of the context in 16 bits, or in 8 or 4: not exact, 1.7 or 2.6 times as many tokens fit; Muse and Gemma: f16|int8|k6v4|q4_0, not exact, 1.9, 2.9 or 3.6 times as many)
        --kv-spill GIB (stream old KV blocks to page-locked RAM, default 0 = off)  --kv-window N (blocks of 4096 positions kept in VRAM, default auto)
        --picture-tokens 70|140|280|560|1120 (Gemma: how closely it looks at a picture, default 280)
Sampling: --n 2048  --temp, --top-p, --min-p, --top-k (chat, and serve for requests that name none: values for each model, see docs/USAGE.md; bench: --temp 0)  --seed N  --repeat 1.0 --window 64  --frequency 0  --presence 0";

const KNOWN_OPTIONS: &[&str] = &[
    "api-key", "aside", "at", "bar", "belt", "bind", "browser", "card",
    "checkpoints", "chunk", "copy", "ctx", "draft", "effort", "engine-port",
    "eyes", "eyes-memory", "file", "frequency", "from", "gpu", "guess",
    "hosts", "ids", "json", "keep-chats", "keep-free", "keep-idle", "kernels",
    "kv", "kv-spill", "kv-window", "lan", "lan-bind", "lan-port", "layers",
    "learn", "lora", "lora-scale", "memory", "min-p", "mode", "model",
    "models", "n", "out", "park", "parts", "picture", "picture-tokens",
    "ple", "port", "pp", "prefill-cpu-cost", "prefill-cpu-cost-1k",
    "presence", "progress", "ram", "repeat", "reserve", "rounds", "router",
    "save", "save-ids", "seed", "set", "shape", "simd", "slot-save-path",
    "slots", "ssd", "swaps", "system", "system-append", "table", "tailscale", "temp",
    "text", "tg", "threads", "timeline", "to", "top-k", "top-p", "turns",
    "ui", "unload-after", "verify", "vram", "window",
];
const UNSIGNED_INTEGER_OPTIONS: &[&str] = &[
    "belt", "checkpoints", "copy", "ctx", "from", "gpu", "guess", "kv-window",
    "layers", "n", "picture-tokens", "pp", "rounds", "seed", "slots", "swaps",
    "threads", "tg", "window",
];
const FLOAT_OPTIONS: &[&str] = &[
    "bar", "card", "frequency", "keep-chats", "keep-free", "keep-idle",
    "kv-spill", "lan-port", "lora-scale", "memory", "min-p", "park",
    "prefill-cpu-cost", "prefill-cpu-cost-1k", "presence", "progress", "ram",
    "repeat", "reserve", "temp", "top-p", "unload-after",
];

fn validate_option(k: &str, v: &str) -> Result<(), String> {
    if UNSIGNED_INTEGER_OPTIONS.contains(&k) {
        let valid = if k == "seed" { v.parse::<u64>().is_ok() } else { v.parse::<usize>().is_ok() };
        if !valid { return Err(format!("--{k}: '{v}' is not a valid integer")); }
    }
    if k == "top-k" && v.parse::<i32>().is_err() {
        return Err(format!("--{k}: '{v}' is not a valid integer"));
    }
    if FLOAT_OPTIONS.contains(&k) && v.parse::<f64>().is_err() {
        return Err(format!("--{k}: '{v}' is not a valid number"));
    }
    if FLOAT_OPTIONS.contains(&k) {
        let n = v.parse::<f64>().unwrap();
        if matches!(k, "prefill-cpu-cost" | "prefill-cpu-cost-1k") && (!n.is_finite() || n <= 0.0) {
            return Err(format!("--{k} must be positive and finite"));
        }
        if matches!(k, "lora-scale" | "keep-free" | "kv-spill") && (!n.is_finite() || n < 0.0) {
            return Err(format!("--{k} must be non-negative and finite"));
        }
        if k == "keep-idle" && (!n.is_finite() || n <= 0.0) {
            return Err(format!("--{k} must be a number of seconds above 0"));
        }
        if k == "unload-after" && !(n > 0.0 && n <= 1e6) {
            return Err(format!("--{k} must be a number of minutes above 0"));
        }
        if k == "progress" && (!n.is_finite() || n < 0.0) {
            return Err(format!("--{k} must be a number of seconds, or 0"));
        }
    }
    match k {
        "kv" => { run::Kv::parse(v)?; }
        "eyes-memory" => { picture::EyesMemory::parse(v)?; }
        "ssd" if !matches!(v, "auto" | "on" | "off") => return Err(format!("--ssd {v}: it is auto, on or off")),
        "table" if !matches!(v, "auto" | "ram" | "disk") => return Err(format!("--table {v}: it is auto, ram or disk")),
        "simd" if !matches!(v, "avx2" | "avx512") => return Err(format!("--simd: '{v}' is neither avx2 nor avx512")),
        "turns" if !matches!(v, "reading" | "even" | "writing") => return Err(format!("--turns: '{v}' is none of reading, even, writing")),
        "learn" | "lan" | "tailscale" | "browser" | "aside" if !matches!(v, "on" | "off") => return Err(format!("--{k} {v}: it is on or off")),
        "mode" if !matches!(v, "decode" | "prefill") => return Err(format!("--mode {v}: it is decode or prefill")),
        "set" if !matches!(v, "bar" | "memory" | "swaps" | "guess" | "copy") => return Err(format!("--set {v}: unknown setting")),
        _ => {}
    }
    Ok(())
}

pub struct Args { pub pos: Vec<String>, opt: HashMap<String, String> }
impl Args {
    fn parse(it: impl Iterator<Item = String>) -> Result<Args, String> {
        let (mut pos, mut opt) = (vec![], HashMap::new());
        let mut it = it.peekable();
        while let Some(a) = it.next() {
            match a.strip_prefix("--") {
                // the options that may stand alone
                Some(k @ ("ui" | "router")) => {
                    let v = it.next_if(|v| v == "on" || v == "off");
                    if v.is_none() && it.peek().is_some_and(|v| !v.starts_with("--")) {
                        return Err(format!("--{k} expects on or off"));
                    }
                    opt.insert(k.into(), v.unwrap_or("on".into()));
                }
                Some(k) => {
                    if !KNOWN_OPTIONS.contains(&k) { return Err(format!("unknown option --{k}")); }
                    let v = it.next().ok_or_else(|| format!("--{k} needs a value"))?;
                    if v.starts_with("--") { return Err(format!("--{k} needs a value")); }
                    validate_option(k, &v)?;
                    opt.insert(k.to_string(), v);
                }
                None => pos.push(a),
            }
        }
        Ok(Args { pos, opt })
    }
    pub fn str(&self, k: &str) -> Option<&str> { self.opt.get(k).map(|s| s.as_str()) }
    pub fn num<T: std::str::FromStr>(&self, k: &str, d: T) -> Result<T, String> {
        match self.opt.get(k) { None => Ok(d), Some(v) => v.parse().map_err(|_| format!("--{k}: '{v}' is not a valid number")) }
    }
    pub fn sampling(&self) -> Result<Sampling, String> {
        let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64);
        Ok(Sampling { temp: self.num("temp", 0.7)?, top_p: self.num("top-p", 0.95)?, min_p: self.num("min-p", 0.005)?, top_k: self.num("top-k", 0)?, seed: self.num("seed", seed)?,
            penalty: Penalty { repeat: self.num("repeat", 1.0)?, window: self.num("window", 64)?, frequency: self.num("frequency", 0.0)?, presence: self.num("presence", 0.0)?, ..Default::default() } })
    }
}

fn model_dir(a: &Args) -> Result<PathBuf, String> {
    let (name, file) = match a.str("model").unwrap_or("nemochonk") {
        "nemochonk" => ("NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE", ""),
        // the draft head lies in the same folder, so the first part of the model itself is named
        "qwen4" => ("Qwen4-35B-A3B-GGUF/UD-Q8_K_XL", "Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf"),
        "qwen4-4bit" => ("Qwen4-35B-A3B-GGUF/UD-Q4_K_XL", "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"),
        "qwen4-3bit" => ("Qwen4-35B-A3B-GGUF/UD-Q3_K_XL", "Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf"),
        "qwen4-unbound" => ("Qwen4-35B-A3B-Unbound-GGUF/Q4_K_M-Paired", "Qwen4-35B-A3B-Unbound-Q4_K_M-Paired-00001-of-00002.gguf"),
        "flash-next" => ("Qwen3.8-Flash-Next-UD-Q4_K_XL-GGUF", "Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf"),
        "muse" => ("Muse-Glimmer-1.5-30B-Unbound-GGUF", "Muse-Glimmer-1.5-30B-Unbound-Q4_K_M.gguf"),
        "muse-int4" => ("Muse-Glimmer-1.5-30B-INT4", "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"),
        "muse-3bit" => ("Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF", "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf"),
        "muse-ora" => ("Muse-Glimmer-1.5-30B-Ora-3.1bpw", "Muse-Glimmer-1.5-30B-Ora-3.1bpw.gguf"),
        "deepseek" => ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF", "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00005.gguf"),
        "gemma-26b-qat" => ("gemma-4-26B-A4B-it-qat-GGUF", "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf"),
        "gemma-26b" => ("gemma-4-26B-A4B-it-GGUF", "gemma-4-26B-A4B-it-UD-Q4_K_M.gguf"),
        "gemma-26b-8bit" => ("gemma-4-26B-A4B-it-GGUF", "gemma-4-26B-A4B-it-UD-Q8_K_XL.gguf"),
        "gemma-31b-qat" => ("gemma-4-31B-it-qat-GGUF", "gemma-4-31B-it-qat-UD-Q4_K_XL.gguf"),
        "gemma-31b" => ("gemma-4-31B-it-GGUF", "gemma-4-31B-it-Q4_K_S.gguf"),
        "hy4" => ("Hy4.1-flash-GGUF", "Hy4.1-flash-IQ2_M-00001-of-00002.gguf"),
        m => return gguf::folder_of_model(m.into()),
    };
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let d = exe.ancestors().map(|d| d.join("models").join(name)).find(|d| d.is_dir()).ok_or_else(|| format!("no models/{name} folder found: use --model DIR"))?;
    Ok(if file.is_empty() { d } else { d.join(file) })
}

fn gpu_wanted(a: &Args) -> Result<Option<usize>, String> { a.str("gpu").map(|_| a.num("gpu", 0)).transpose() }

/// What the model is by its header, which is read once, and whether it is Qwen3.8-Flash-Next. A finetune's name need not tell.
fn family_guess(a: &Args) -> (tok::Family, bool) {
    // file by file: the page asks about every model there is, not only about the one that runs
    static SEEN: std::sync::Mutex<std::collections::BTreeMap<PathBuf, (tok::Family, bool)>> = std::sync::Mutex::new(std::collections::BTreeMap::new());
    if let Ok(m) = model_dir(a) {
        let known = SEEN.lock().unwrap().get(&m).copied();
        if let Some(f) = known.or_else(|| gguf::Gguf::open(&m).ok().map(|g| (tok::Family::of(&g), is_next(&g)))) { SEEN.lock().unwrap().insert(m, f); return f; }
    }
    let m = model_dir(a).map_or(String::new(), |m| m.to_string_lossy().to_lowercase());
    (if m.contains("qwen") { tok::Family::Qwen } else if m.contains("muse") { tok::Family::Muse } else if m.contains("deepseek") { tok::Family::DeepSeek } else if m.contains("hy4") { tok::Family::Hy4 } else { tok::Family::Tekken }, m.contains("flash-next"))
}
/// --picture-tokens N: how closely Gemma 4 looks at a picture.
fn picture_tokens(a: &Args) -> Result<(), String> {
    let n = a.num("picture-tokens", 280usize)?;
    if !picture::GEMMA_SIZES.contains(&n) { return Err(format!("--picture-tokens {n}: Gemma 4 knows {}", picture::GEMMA_SIZES.map(|x| x.to_string()).join(", "))); }
    picture::GEMMA_TOKENS.store(n, std::sync::atomic::Ordering::Relaxed);
    Ok(())
}
/// The picture reader's file: models\NemoChonk-llama\mmproj-*.gguf, for Qwen4 and Muse mmproj-*.gguf beside the model or one folder up, or --eyes FILE.
fn eyes_file(a: &Args) -> Option<PathBuf> {
    match a.str("eyes") { Some("off") => return None, Some(f) => return Some(f.into()), None => {} }
    let model = model_dir(a).ok()?;
    let dir = if model.is_dir() { model } else { model.parent()?.to_path_buf() };
    let is = |n: &str| (n.starts_with("mmproj-") || n.ends_with("-mmproj.gguf")) && n.ends_with(".gguf");
    let find = |dir: PathBuf, kind: picture::Kind| std::fs::read_dir(dir).ok()?.filter_map(|e| e.ok()).map(|e| e.path())
        .find(|p| p.file_name().is_some_and(|n| is(&n.to_string_lossy())) && gguf::Gguf::open(p).is_ok_and(|g| picture::Kind::of(&g) == Some(kind)));
    let up = dir.parent()?.to_path_buf();
    // a finetune without one: more training rarely touches the picture reader, so that of another model of its family will do
    let near = |kind: picture::Kind, wide: i64| gguf::draft_near(&dir, is, |g, _| picture::Kind::of(g) == Some(kind) && g.int("clip.vision.projection_dim").is_none_or(|n| n == wide));
    let (family, next) = family_guess(a);
    if family == tok::Family::DeepSeek { return find(dir, picture::Kind::Deep).or_else(|| find(up, picture::Kind::Deep)); }
    if family == tok::Family::Gemma {
        let wide = gguf::Gguf::open(&model_dir(a).ok()?).ok()?.int("gemma4.embedding_length")?;
        let of = |f: PathBuf| gguf::Gguf::open(&f).is_ok_and(|g| g.int("clip.vision.projection_dim") == Some(wide)).then_some(f);
        return find(dir.clone(), picture::Kind::Gemma).and_then(of).or_else(|| near(picture::Kind::Gemma, wide));
    }
    if family == tok::Family::Qwen { return find(dir.clone(), picture::Kind::Qwen).or_else(|| find(up, picture::Kind::Qwen)).or_else(|| near(picture::Kind::Qwen, if next { flash::model::H } else { qwen4::model::H } as i64)); }
    if family == tok::Family::Muse { return find(dir.clone(), picture::Kind::Muse).or_else(|| find(up.clone(), picture::Kind::Muse)).or_else(|| near(picture::Kind::Muse, muse::model::H as i64)); }
    if family == tok::Family::Hy4 { return find(dir.clone(), picture::Kind::Hy).or_else(|| find(up.clone(), picture::Kind::Hy)).or_else(|| near(picture::Kind::Hy, hy4::model::H as i64)); }
    find(up.join("NemoChonk-llama"), picture::Kind::Nemo).or_else(|| near(picture::Kind::Nemo, nemochonk::model::H as i64)).or_else(|| find(dir, picture::Kind::Qwen)).or_else(|| find(up, picture::Kind::Qwen))
}

fn prefill_cost(a: &Args) -> Result<(f64, Option<f64>), String> {
    let positive = |name| {
        let v = a.num(name, 1.0f64)?;
        if v.is_finite() && v > 0.0 { Ok(v) } else { Err(format!("--{name} must be positive and finite")) }
    };
    let fixed = positive("prefill-cpu-cost")?;
    let per_1k = a.str("prefill-cpu-cost-1k").map(|_| positive("prefill-cpu-cost-1k")).transpose()?;
    Ok((fixed, per_1k))
}

#[test]
fn validate_prefill_cost() {
    let parse = |s: &str| prefill_cost(&Args::parse(s.split_whitespace().map(str::to_owned))?);
    assert_eq!(parse("").unwrap(), (1.0, None));
    assert_eq!(parse("--prefill-cpu-cost 64 --prefill-cpu-cost-1k 4").unwrap(), (64.0, Some(4.0)));
    for key in ["prefill-cpu-cost", "prefill-cpu-cost-1k"] {
        for v in ["0", "-1", "NaN", "inf", "bad"] { assert!(parse(&format!("--{key} {v}")).is_err()); }
    }
}

/// A test of `qwen4::engine`; with --model flash-next or agnes, the same with that model's sizes and kernels.
macro_rules! here { ($f:ident($($x:expr),*)) => { if NEXT_TESTS.load(std::sync::atomic::Ordering::Relaxed) { flash::engine::$f($($x),*) } else if AGNES_TESTS.load(std::sync::atomic::Ordering::Relaxed) { agnes::engine::$f($($x),*) } else { qwen4::engine::$f($($x),*) } } }
static NEXT_TESTS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static AGNES_TESTS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
const DECENT: usize = 65536; // tokens of context
const LONGEST: usize = 1 << 20; // the longest any of the models was made for; each stops at its own limit
/// Bytes of RAM Pyroclast leaves alone: for Windows and the picture reader.
/// Hy4 locks more RAM than any other model, in one piece: there a sixteenth of the PC's memory stays free, 4 GiB or more.
fn ram_left(a: &Args) -> usize {
    let gib = (1u64 << 30) as f64;
    let head = if family_guess(a).0 == tok::Family::Hy4 { win::total_ram().map_or(4.0 * gib, |n| (n as f64 / 16.0).max(4.0 * gib)) } else { gib };
    (head + if eyes_file(a).is_some() { 0.9 * gib } else { 0.0 }) as usize
}

/// Threads for the experts on the processor. By itself Pyroclast takes no more than 16, but whoever has more cores may ask for them:
/// on one with 32, reading was 2 to 10% faster that way (issue 156). `cores`: 0 if that cannot be found out.
fn threads_for(cores: usize, asked: Option<usize>) -> usize {
    match asked { None => if cores == 0 { 16 } else { cores.min(16) }, Some(n) => n.clamp(1, cores.max(16)) }
}
/// GiB of VRAM the driver takes only while the engine is made, after `reserve_for` has looked: dense models, and those with experts, where most of it goes
/// while the experts are loaded. Measured under Windows on an RX 7900 XTX: 0.02 to 0.03, and 0.55 to 0.67 with NemoChonk and Qwen4, however large the reserve
/// and however much RAM is page-locked. Nobody has measured it under Linux: less there only means that more stays free.
const LATE: (f64, f64) = (0.05, 0.7);
/// What the engine must leave so that `keep` stays free in the end, for --keep-free. All in GiB: `now` is in use on the card with the weights loaded,
/// `ours` of it are the weights, `before` was in use before the start. The rest is the driver's share and other programs.
fn reserve_for(keep: f64, now: f64, ours: f64, before: f64, dense: bool) -> f64 { keep + (now - ours).max(before) + if dense { LATE.0 } else { LATE.1 } }
#[cfg(test)]
#[test] fn what_is_to_stay_free_comes_on_top() {
    let near = |a: f64, b: f64| (a - b).abs() < 1e-9;
    assert!(near(reserve_for(0.5, 19.3, 19.0, 0.0, true), 0.8 + LATE.0)); // nothing but the driver beside us
    assert!(near(reserve_for(1.5, 21.0, 19.0, 1.1, true), 3.5 + LATE.0)); // a desktop too
    assert!(near(reserve_for(1.5, 19.5, 19.0, 1.1, false), 2.6 + LATE.1)); // others were moved out of the card for a moment: they come back
}
#[cfg(test)]
#[test] fn more_threads_only_if_asked_for() {
    for (cores, asked, want) in [(8, None, 8), (32, None, 16), (0, None, 16), (32, Some(32), 32), (32, Some(64), 32), (24, Some(20), 20), (8, Some(12), 12), (8, Some(32), 16), (0, Some(32), 16), (32, Some(0), 1)] { assert_eq!(threads_for(cores, asked), want, "{cores} cores, {asked:?}"); }
}
/// Whether a file with Qwen4's architecture is the wider Qwen3.8-Flash-Next.
fn is_next(g: &gguf::Gguf) -> bool { g.int("qwen4exp.embedding_length") == Some(flash::model::H as i64) }
/// Whether it is Agnes 3.1 Flash: as wide as Qwen4 35B-A3B, but with more blocks. With its draft head it says one more.
fn is_agnes(g: &gguf::Gguf) -> bool { g.int("qwen4exp.embedding_length") == Some(agnes::model::H as i64) && g.int("qwen4exp.block_count").is_some_and(|n| n as usize == agnes::model::BLOCKS || n as usize == agnes::model::BLOCKS + 1) }
/// The same for each of the three models with Qwen4's architecture: `$m` is the folder of the one that `$g` is.
macro_rules! sized { ($g:expr, $m:ident, $e:expr) => { if crate::is_next($g) { use crate::flash as $m; $e } else if crate::is_agnes($g) { use crate::agnes as $m; $e } else { use crate::qwen4 as $m; $e } } }
pub(crate) use sized;
/// The models whose old context cannot go to RAM. DeepSeek has no kernels for that. Flash-Next's and Agnes's have never been checked against the normal ones:
/// `spill-test` knows only the sizes of the 35B model.
fn no_spill(deepseek: bool, next: bool, agnes: bool) -> Option<&'static str> { if deepseek { Some("DeepSeek") } else if next { Some(flash::sizes::NAME) } else if agnes { Some(agnes::sizes::NAME) } else { None } }
/// Qwen4's n-gram table stays on the SSD if RAM cannot hold it beside the experts (--table ram|disk decides otherwise). Prompts are
/// read a little faster with the table in RAM. So it goes there, and experts live in VRAM alone, as long as that leaves a decent context.
/// `vram`: bytes the card has for Pyroclast.
fn table_on_disk(a: &Args, g: &gguf::Gguf, draft: bool, vram: usize) -> Result<Option<rows::Rows>, String> {
    let want = a.str("table").unwrap_or("auto");
    if !matches!(want, "auto" | "ram" | "disk") { return Err(format!("--table {want}: it is auto, ram or disk")); }
    let gib = (1u64 << 30) as f64;
    let (table, one, experts, weights) = sized!(g, q, q::model::Model::sizes(g, draft)?);
    let (besides, context_in) = sized!(g, q, (q::engine::besides as fn(usize, usize) -> usize, q::engine::context_in as fn(usize, run::Kv) -> Result<usize, String>));
    let free = match a.str("ram") { Some(_) => Some((a.num("ram", 0.0)? * gib) as usize), None => win::free_ram().map(|n| n.saturating_sub(ram_left(a))) };
    let needs = table + experts + besides(a.num("chunk", 16384usize)?.clamp(256, 32768), a.num("checkpoints", 16)?);
    if want == "ram" || want == "auto" && free.is_none_or(|n| n >= needs) { return Ok(None); }
    // about what is left on the card for the context if the experts that RAM cannot hold live there: 2 GiB are buffers
    let left = vram.saturating_sub(weights + (2 << 30) + (needs - free.unwrap_or(needs).min(needs)).next_multiple_of(one));
    if want == "auto" && context_in(left, a.str("kv").map_or(Ok(run::Kv::F16), run::Kv::parse)?)? >= DECENT.min(a.num("ctx", LONGEST)?) {
        logging::warn(format!("RAM is short: with --table disk the word table for the layers ({:.1} GiB) would stay on the SSD, for a longer context", table as f64 / gib));
        return Ok(None);
    }
    let r = sized!(g, q, q::model::Model::table(g)?);
    let told = format!("{:.0} thousand reads per second", r.speed / 1000.0);
    if want == "auto" && !r.fast() { logging::warn(format!("RAM is short, but the drive with the model is too slow to help ({told}): an SSD would")); return Ok(None); }
    logging::info_err(format!("{}the word table for the layers ({:.1} GiB) stays on the drive: {told}", if want == "auto" { "RAM is short: " } else { "" }, table as f64 / gib));
    Ok(Some(r))
}

/// --ple: Qwen4's n-gram table from a file of its own, with its scale if it has one.
fn other_table(g: &mut gguf::Gguf, file: &str) -> Result<(), String> { g.adopt(std::path::Path::new(file), "per_layer_token_embd.weight", "per_layer_token_embd.scale") }

/// Gemma's draft model lies next to it or to its like: mtp-*.gguf.
fn gemma_draft(a: &Args, g: &gguf::Gguf, wide: usize) -> Option<PathBuf> {
    match a.str("draft") { Some("off") => None, Some(d) => Some(PathBuf::from(d)), None => borrowed(&g.dir, gguf::draft_near(&g.dir, |n| n.starts_with("mtp-"), |d, beside| beside || gemma::draft::Draft::fits(d, wide))) }
}
/// Whether a file can be Muse's draft model. Says so if one that lies beside the model cannot: it is there to be used.
fn muse_draft(d: &gguf::Gguf, beside: bool) -> bool {
    let r = muse::draft::Draft::usable(d);
    if let (Err(e), true) = (&r, beside) { logging::warn(format!("the draft model {} is left out: {e}", d.paths[0].display())); }
    r.is_ok()
}
/// Says so if a draft model lies in another folder than the model's, `dir`.
fn borrowed(dir: &std::path::Path, file: Option<PathBuf>) -> Option<PathBuf> { if let Some(f) = file.as_ref().filter(|f| f.parent() != Some(dir)) { logging::info_err(format!("this model came without a draft model: guessing ahead with {}", f.display())); } file }

/// The formats that a model's kernels take its word table for the layers in.
fn table_kinds(g: &gguf::Gguf) -> impl Fn(u32) -> bool + use<> {
    let of = |name: &[u8]| matches!(g.meta.get("general.architecture"), Some(gguf::Value::Str(s)) if s == name);
    let (deepseek, qwen, hy4) = (of(b"deepseek41"), of(b"qwen4exp"), of(b"hy_v4_flash"));
    move |ty| gguf::is_table(ty) || (qwen || deepseek) && gguf::is_more_table(ty) || deepseek && gguf::is_k_table(ty) || hy4 && gguf::is_hy4_table(ty)
}
/// Whether a model has such a table.
fn table_fits(g: &gguf::Gguf) -> bool { g.tensor("per_layer_token_embd.weight").is_ok_and(|t| table_kinds(g)(t.ty)) }

fn load(a: &Args) -> Result<(Box<dyn Engine>, tok::Tokenizer), String> {
    let t0 = Instant::now();
    let eyes_memory = picture::EyesMemory::parse(a.str("eyes-memory").unwrap_or("auto"))?;
    cpu::choose(a.str("simd"))?;
    if a.str("lora").is_none() && a.str("lora-scale").is_some() { return Err("--lora-scale needs --lora FILE".into()); }
    let lora_scale = match a.str("lora") {
        Some(_) => {
            let s: f32 = a.num("lora-scale", 1.0f32)?;
            if !s.is_finite() || s < 0.0 { return Err("--lora-scale must be non-negative and finite".into()); }
            Some(s)
        }
        None => None,
    };
    let (prefill_cpu_cost, prefill_cpu_cost_1k) = prefill_cost(a)?;
    // whoever sets the cost by hand means it relative to the estimate itself
    let cpu_pace = ["prefill-cpu-cost", "prefill-cpu-cost-1k"].iter().any(|k| a.str(k).is_some()).then_some((1.0, 1.0));
    let mut g = gguf::Gguf::open(&model_dir(a)?)?;
    let tk = tok::Tokenizer::load(&g)?;
    if a.str("lora").is_some() && tk.family != tok::Family::Muse { return Err("--lora is only for Muse Glimmer 1.5".into()); }
    // the page and settings.json give only the name of the file
    let lora_file = a.str("lora").map(|f| if std::path::Path::new(f).exists() || f.contains(['/', '\\']) { f.to_string() } else { gguf::adapter_near(&g.dir, f).map_or(f.to_string(), |p| p.to_string_lossy().into_owned()) });
    let lora_prepared = match (lora_file.as_deref(), lora_scale) {
        (Some(file), Some(scale)) if scale > 0.0 => Some(muse::lora::Lora::prepare(std::path::Path::new(file), scale)?),
        _ => None,
    };
    let (hy4_nextn, hy4_draft_file) = if tk.family == tok::Family::Hy4 {
        let kv = a.str("kv").map_or(Ok(run::Kv::F16), run::Kv::parse)?;
        if kv != run::Kv::F16 { return Err(format!("--kv {}: Hy4 keeps its latent KV and indexer caches in f16 only", kv.name())); }
        if a.num("kv-spill", 0.0f64)? != 0.0 { return Err("--kv-spill is not supported for Hy4 models".into()); }
        let off = a.str("draft") == Some("off");
        let mut nextn = !off && a.str("draft") == Some("on");
        let mut file = if off { None } else { a.str("draft").filter(|x| *x != "on").map(PathBuf::from) };
        if !off && file.is_none() && a.str("draft").is_none() {
            if let Some(p) = gguf::draft_near(&g.dir, |n| { let n = n.to_lowercase(); n.starts_with("dfly") || n.ends_with("-dfly.gguf") }, |d, _| hy4::draft::Dfly::fits(d)) { file = Some(p); nextn = false; }
        }
        (nextn, file)
    } else { (false, None) };
    let (qwen, deepseek, hy4) = (tk.family == tok::Family::Qwen, tk.family == tok::Family::DeepSeek, tk.family == tok::Family::Hy4);
    if a.num("kv-spill", 0.0f64)? > 0.0 { if let Some(m) = no_spill(deepseek, is_next(&g), is_agnes(&g)) { return Err(format!("--kv-spill does not work with {m}: please leave it out")); } }
    if let Some(file) = a.str("ple") {
        if !qwen && !deepseek && !hy4 { return Err("--ple is only for Qwen4, DeepSeek and Hy4 models".into()); }
        other_table(&mut g, file)?;
    } else if (qwen || deepseek || hy4) && !table_fits(&g) {
        if let Some(p) = gguf::table_near(&g.dir, table_kinds(&g)) { logging::info_err(format!("the word table for the layers comes from {}", p.display())); other_table(&mut g, &p.to_string_lossy())?; }
    }
    // Windows moves VRAM to system RAM when programs together ask for too much, and everything crawls from then on.
    // The driver takes another 1 GiB for itself (see --vram 1); 1 GiB more stays free.
    let before = win::vram_in_use();
    hip::init(gpu_wanted(a)?)?;
    let gpu = hip::gpu();
    let others = win::of_card(&before, gpu.luid, &gpu.pci).unwrap_or(2.0);
    let card = a.num("card", 1024.0f64)?.min(hip::mem_info().1 as f64 / (1u64 << 30) as f64);
    // (least reserve, what stays free besides the other programs' share): cards with little VRAM cannot spare as much
    // Muse and the dense Gemma take all their VRAM at the start and fetch nothing later: the driver's share and a little are enough
    let dense = tk.family == tok::Family::Muse || tk.family == tok::Family::Gemma && gemma::dense::model::Model::known(&g);
    let (least, more) = if dense { (3.0, 1.25) } else if card > 19.0 { (4.0, 2.0) } else if card > 14.0 { (2.5, 2.0) } else { (1.5, 1.25) };
    let keep = a.str("keep-free").map(|_| a.num("keep-free", 0.0f64)).transpose()?.map(|mib| mib / 1024.0);
    if keep.is_some_and(|k| !k.is_finite() || k < 0.0) { return Err("--keep-free must be non-negative and finite: MiB of graphics memory".into()); }
    if keep.is_some() && a.str("reserve").is_some() { return Err("--keep-free and --reserve do not go together: please give only one of them".into()); }
    // With --keep-free only a guess until the weights are loaded: then the driver's share can be measured.
    let mut reserve = match keep { Some(k) => k + others + 1.0 + if dense { LATE.0 } else { LATE.1 }, None => a.num("reserve", f64::max(least, ((others + more) * 4.0).ceil() / 4.0))? };
    logging::info_err(format!("Pyroclast {VERSION} on {} ({}, {}, {card:.0} GiB), processor with {} cores, {} | other programs hold {others:.1} GiB of VRAM, reserving {reserve:.2} GiB", gpu.name, gpu.chip, gpu.family(), cpu::cores().len(), cpu::kind()));
    let mut drafts: Vec<PathBuf> = vec![]; // Muse keeps what its draft model has seen of a chat
    let mut paced = "Ryzen 9 9950X3D"; // whose times the processor's are compared with
    enum Loaded { N(nemochonk::model::Model), Q(qwen4::model::Model), F(flash::model::Model), A(agnes::model::Model), M(muse::model::Model, Option<muse::draft::Draft>), D(deepseek::model::Model), G(gemma::dense::model::Model, Option<gemma::draft::Draft>), X(gemma::moe::model::Model), H(hy4::model::Model) }

    let (m, vram, dg) = if tk.family == tok::Family::Muse {
        // the draft model lies next to the model: dflash-*.gguf or *-dflash.gguf
        let file = match a.str("draft") { Some("off") => None, Some(d) => Some(PathBuf::from(d)), None => borrowed(&g.dir, gguf::draft_near(&g.dir, |n| n.starts_with("dflash-") || n.ends_with("-dflash.gguf"), muse_draft)) };
        drafts.extend(file.clone());
        // before the model is read, which takes long
        let dg = file.map(|f| gguf::Gguf::open_draft(&f).and_then(|d| match muse::draft::Draft::usable(&d) { Ok(()) => Ok(d), Err(e) => Err(format!("the draft model {} cannot be used: {e}. --draft FILE names another one, --draft off does without", d.paths[0].display())) })).transpose()?;
        let m = muse::model::Model::load(&g, 16)?;
        let d = dg.map(|d| muse::draft::Draft::load(&d, 16)).transpose()?;
        let v = m.vram + d.as_ref().map_or(0, |d| d.vram);
        (Loaded::M(m, d), v, None)
    } else if tk.family == tok::Family::Hy4 {
        let file = borrowed(&g.dir, hy4_draft_file);
        let dg = file.as_ref().map(|f| gguf::Gguf::open_draft(f)).transpose()?;
        let m = hy4::model::Model::load_models(&g, 16, hy4_nextn, dg.as_ref())?;
        let v = m.vram;
        (Loaded::H(m), v, None)
    } else if tk.family == tok::Family::Gemma && gemma::moe::model::Model::known(&g) {
        let dg = gemma_draft(a, &g, gemma::moe::model::H).map(|f| gguf::Gguf::open_draft(&f)).transpose()?;
        let m = gemma::moe::model::Model::load(&g, dg.as_ref(), 16)?;
        let v = m.vram;
        paced = "Ryzen 7 5800X3D";
        (Loaded::X(m), v, None)
    } else if tk.family == tok::Family::Gemma {
        let m = gemma::dense::model::Model::load(&g, 16)?;
        let d = gemma_draft(a, &g, gemma::dense::model::H).map(|f| gemma::draft::Draft::load(&gguf::Gguf::open_draft(&f)?, gemma::dense::model::H, gemma::dense::model::HEADS, 16)).transpose()?;
        let v = m.vram + d.as_ref().map_or(0, |d| d.vram);
        (Loaded::G(m, d), v, None)
    } else if deepseek {
        // the guesser lies next to the model: dspark-*.gguf
        let file = match a.str("draft") { Some("off") => None, Some(d) => Some(PathBuf::from(d)), None => std::fs::read_dir(&g.dir).ok().and_then(|d| d.filter_map(|e| e.ok()).map(|e| e.path()).find(|p| p.file_name().is_some_and(|n| { let n = n.to_string_lossy(); n.starts_with("dspark-") && n.ends_with(".gguf") }))) };
        let dg = file.map(|f| gguf::Gguf::open_draft(&f)).transpose()?;
        let m = deepseek::model::Model::load(&g, dg.as_ref(), 16)?;
        let v = m.vram;
        (Loaded::D(m), v, None)
    } else if qwen {
        // the draft head lies next to the model: mtp-*.gguf
        let file = match a.str("draft") { Some("off") => None, Some(d) => Some(PathBuf::from(d)), None => {
            let (head, wide) = sized!(&g, q, (q::model::BLOCKS, q::model::H));
            let head = format!("blk.{head}.nextn.eh_proj.weight");
            let within = g.tensors.contains_key(&head); // then only a head that lies beside the model comes before the model's own
            borrowed(&g.dir, gguf::draft_near(&g.dir, |n| n.starts_with("mtp-"), |d, beside| beside || !within && d.tensors.get(&head).is_some_and(|t| t.dims == [2 * wide, wide])))
        } };
        let dg = file.map(|f| gguf::Gguf::open_draft(&f)).transpose()?;
        // or it is part of the file
        let own = dg.is_none() && a.str("draft") != Some("off") && g.tensors.contains_key(&format!("blk.{}.nextn.eh_proj.weight", sized!(&g, q, q::model::BLOCKS)));
        let rows = table_on_disk(a, &g, dg.is_some() || own, ((card - reserve).max(0.0) * (1u64 << 30) as f64) as usize)?;
        let (m, v) = if is_next(&g) { let m = flash::model::Model::load(&g, dg.as_ref().or(own.then_some(&g)), 16, rows)?; let v = m.vram; (Loaded::F(m), v) } else if is_agnes(&g) { let m = agnes::model::Model::load(&g, dg.as_ref().or(own.then_some(&g)), 16, rows)?; let v = m.vram; (Loaded::A(m), v) } else { let m = qwen4::model::Model::load(&g, dg.as_ref().or(own.then_some(&g)), 16, rows)?; let v = m.vram; (Loaded::Q(m), v) };
        let dg = if own { Some(gguf::Gguf::open(&model_dir(a)?)?) } else { dg }; (m, v, dg) } else {
        // the draft head lies next to the model: models\NemoChonk-MTP, or mtp-*.gguf in the model's own folder
        let dir = match a.str("draft") { Some("off") => None, Some(d) => Some(PathBuf::from(d)), None => g.dir.ancestors().skip(1).take(3).map(|p| p.join("NemoChonk-MTP")).find(|d| d.is_dir())
            .or_else(|| std::fs::read_dir(&g.dir).ok()?.flatten().map(|e| e.path()).find(|p| p.file_name().is_some_and(|n| { let n = n.to_string_lossy(); n.starts_with("mtp-") && n.ends_with(".gguf") }))) };
        // or it is part of the file
        let own = dir.is_none() && a.str("draft") != Some("off") && g.tensors.contains_key(&format!("blk.{}.nextn.eh_proj.weight", nemochonk::model::BLOCKS));
        let dg = if own { Some(gguf::Gguf::open(&model_dir(a)?)?) } else { dir.map(|d| gguf::Gguf::open_draft(&d)).transpose()? };
        let m = nemochonk::model::Model::load(&g, dg.as_ref(), 16, card > 18.0)?;
        if m.iq { paced = if m.quick() { "Ryzen 7 7800X3D" } else { "Ryzen 7 5800X3D" }; }
        let v = m.vram;
        (Loaded::N(m), v, dg)
    };
    let show = |what: &str, ours: usize| if a.str("vram").is_some() { hip::bind_thread(); let g = (1u64 << 30) as f64; let now = win::of_card(&win::vram_in_use(), gpu.luid, &gpu.pci).unwrap_or(0.0); logging::info_err(format!("VRAM {what}: Windows counts {now:.2} GiB; others {others:.2} + ours {:.2}; unexplained {:.2}", ours as f64 / g, now - others - ours as f64 / g)); };
    show("with the weights", vram);
    if let Some(k) = keep {
        let ours = vram as f64 / (1u64 << 30) as f64;
        match win::of_card(&win::vram_in_use(), gpu.luid, &gpu.pci) {
            Some(now) => { reserve = reserve_for(k, now, ours, others, dense); logging::info_err(format!("--keep-free: {:.0} MiB stay free, {:.2} GiB are for the driver and other programs", k * 1024.0, reserve - k)); }
            None => logging::info_err(format!("--keep-free: how much of the card is in use cannot be read here, so {:.2} GiB are left for the driver and other programs, a guess", reserve - k)),
        }
    }
    logging::info_err(format!("weights loaded after {:.1} s ({:.2} GiB in VRAM)", t0.elapsed().as_secs_f32(), vram as f64 / (1u64 << 30) as f64));
    // What the experts may take: without --ram all that is free now, less what Windows and the picture reader need.
    let mut files: Vec<PathBuf> = g.paths.iter().chain(&drafts).cloned().collect();
    if lora_prepared.is_some() {
        if let Some(file) = &lora_file {
            let path = PathBuf::from(file);
            if !files.contains(&path) { files.push(path); }
        }
    }
    *keep::FILES.lock().unwrap() = files;
    let host = match &m { Loaded::N(m) => m.host, Loaded::Q(m) => m.host, Loaded::F(m) => m.host, Loaded::A(m) => m.host, Loaded::M(m, d) => m.table_bytes + d.as_ref().map_or(0, |d| d.host), Loaded::D(m) => m.host, Loaded::G(..) => 0, Loaded::X(m) => m.host, Loaded::H(m) => m.host };
    let gib = |x: f64| (x * (1u64 << 30) as f64) as usize;
    let ram = match a.str("ram") { Some(_) => Some(gib(a.num("ram", 0.0)?).saturating_sub(host)), None => win::free_ram().map(|n| n.saturating_sub(ram_left(a))) };
    // Swaps per batch. Where half of the experts are missing and cheap to fetch, more of them fill the card sooner: 8-bit Qwen4 passes are
    // 5% shorter in the first chats. Flash-Next, with a third missing, writes 5% faster. NemoChonk and 4-bit Qwen4 gained nothing from 32.
    let busy = match &m { Loaded::Q(m) if !m.four => 32, Loaded::F(_) => 32, Loaded::H(_) => 1024, _ => 16 };
    // Text that repeats is copied 7 tokens at a time; Muse has no experts to fetch, so 15 cost it hardly more: 543 instead of 306 tok/s.
    let kv_spill_gib = a.num("kv-spill", 0.0f64)?;
    if !kv_spill_gib.is_finite() || kv_spill_gib < 0.0 { return Err("--kv-spill must be non-negative and finite".into()); }
    let ssd = match a.str("ssd").unwrap_or("auto") { "auto" => None, "on" => Some(true), "off" => Some(false), x => return Err(format!("--ssd {x}: it is auto, on or off")) };
    let alone = matches!(m, Loaded::G(..) | Loaded::X(_));
    let asked = a.str("threads").map(|_| a.num("threads", 16usize)).transpose()?;
    let threads = threads_for(cpu::cores().len(), asked);
    if let Some(n) = asked.filter(|&n| n > threads) { logging::warn(format!("--threads {n} is more than this processor can use: it gets {threads}")); }
    let mut opt = Options { ssd, ram, eyes_memory, cpu_pace, cpu_times: None, prefill_cpu_cost, prefill_cpu_cost_1k,
        chunk: a.num("chunk", 16384usize)?.clamp(256, if alone { 16384 } else { 32768 }).next_multiple_of(128), chunk_asked: a.str("chunk").is_some(), reserve, card: (card * (1u64 << 30) as f64) as usize, threads, ctx: a.num("ctx", LONGEST)?, ctx_asked: a.str("ctx").is_some() || deepseek /* its context is small: a million tokens cost 0.5% of the places for experts */,
        swaps: a.num("swaps", busy)?, belt: a.str("belt").map(|_| a.num("belt", 1)).transpose()?, guess: a.num("guess", if deepseek { deepseek::args::GT } else if matches!(m, Loaded::Q(_) | Loaded::F(_) | Loaded::A(_)) { 5 } else if matches!(m, Loaded::G(..)) { gemma::draft::MOST } else { 3 })?, copy: a.num("copy", if dense { 15 } else if matches!(m, Loaded::H(_)) { 3 /* what its merged launch takes: more is slower and rounds differently */ } else { 7 })?, bar: a.num("bar", if deepseek || matches!(m, Loaded::F(_) | Loaded::H(_)) { 0.45 } else { 0.35 })?, memory: a.num("memory", 160.0)?, checkpoints: a.num("checkpoints", 16)?, park: (a.num("park", 8.0f64)? * (1u64 << 30) as f64) as usize, kv: a.str("kv").map_or(Ok(run::Kv::F16), run::Kv::parse)?, profile: Some(g.dir.join(if tk.family == tok::Family::Hy4 { "hy4.eprof" } else if qwen { "qwen4.eprof" } else if deepseek { "deepseek.eprof" } else { "nemochonk.eprof" })),
        slots: a.num("slots", 1usize)?.clamp(1, server::MOST_SLOTS), kv_spill: (kv_spill_gib * (1u64 << 30) as f64) as usize, kv_window: a.num("kv-window", 0usize)?,
    };
    if let Loaded::H(ref m) = m {
        let reserve = (opt.reserve.max(0.0) * (1u64 << 30) as f64) as usize;
        opt.ctx = opt.ctx.min(hy4::engine::context_limit(hip::mem_info().0, reserve, m.ctx)).max(1);
    }
    let chunk = opt.chunk;
    let mut e: Box<dyn Engine> = match m { Loaded::N(m) => Box::new(nemochonk::engine::Engine::new(m, opt, &|m, n, d, k| m.load_experts(&g, dg.as_ref(), 16, n, d, k))?), Loaded::Q(m) => Box::new(qwen4::engine::Engine::new(m, opt, &|m, n, d, k| m.load_experts(&g, dg.as_ref(), 16, n, d, k))?), Loaded::F(m) => Box::new(flash::engine::Engine::new(m, opt, &|m, n, d, k| m.load_experts(&g, dg.as_ref(), 16, n, d, k))?), Loaded::A(m) => Box::new(agnes::engine::Engine::new(m, opt, &|m, n, d, k| m.load_experts(&g, dg.as_ref(), 16, n, d, k))?), Loaded::M(m, d) => {
        let lora = match (&lora_file, lora_prepared) {
            (Some(file), Some(p)) => {
                let l = muse::lora::Lora::upload(p)?;
                logging::info_err(format!("LoRA adapter: {file} (rank {}, scale {:.2}, for {})", l.rank, l.scale, l.names()));
                Some(l)
            }
            (Some(file), None) => {
                logging::info_err(format!("LoRA adapter: {file} (off: --lora-scale 0)"));
                None
            }
            _ => None,
        };
        Box::new(muse::engine::Engine::new(m, d, opt, lora)?)
    }
    Loaded::D(m) => Box::new(deepseek::engine::Engine::new(m, opt, &|m, n, d, k| m.load_experts(&g, 16, n, d, k))?),
    Loaded::G(m, d) => Box::new(gemma::dense::engine::Engine::new(m, d, opt)?),
    Loaded::X(m) => Box::new(gemma::moe::engine::Engine::new(m, opt, &|m, n, d, k| m.load_experts(&g, 16, n, d, k))?),
    Loaded::H(m) => Box::new(hy4::engine::Engine::new(m, opt, &|m, n, d, k| m.load_experts(&g, 16, n, d, k))?) };
    pins::ready();
    e.set_usual(tk.usual());
    show("with the engine", e.vram_bytes());
    // what became of the wishes
    if a.str("chunk").is_some() && e.opt().chunk < chunk { logging::info_err(format!("--chunk {chunk}: {} is used, the most this model and the free graphics memory allow", e.opt().chunk)); }
    let (wish, most) = (e.opt().ctx, e.max_ctx());
    if a.str("ctx").is_some() && e.all_experts() > 0 && most < wish { logging::info_err(format!("--ctx {wish}: {most} is the longest chat possible here; a smaller --reserve leaves more room")); }
    if e.opt().kv != run::Kv::F16 { logging::info_err(format!("--kv {}: keys and values of the context in {} bits, which is not exact: answers can differ from those with f16", e.opt().kv.name(), e.opt().kv.bits())); }
    if e.all_experts() == 0 { let chunk = e.opt().chunk; logging::info_err(format!("ready after {:.1} s: context up to {}, prompts in chunks of {chunk}, {:.2} GiB of VRAM in all", t0.elapsed().as_secs_f32(), e.max_ctx(), e.vram_bytes() as f64 / (1u64 << 30) as f64)); return Ok((e, tk)); }
    logging::info_err(format!("ready after {:.1} s: {} of {} experts in VRAM, context up to {}, prompts in chunks of {}, {:.0} us per expert over PCIe", t0.elapsed().as_secs_f32(), e.vram_experts(), e.all_experts(), e.max_ctx(), e.opt().chunk.min(chunk), e.pcie()));
    if let Some((read, count)) = e.opt().cpu_pace.filter(|&p| p != (1.0, 1.0)) { logging::info_err(format!("reading prompts: compared with a {paced}, this processor takes {read:.1}× as long to fetch an expert from RAM and {count:.1}× as long to calculate")); }
    Ok((e, tk))
}

fn report(e: &dyn Engine, before: Stats, n: usize, secs: f64) -> String {
    let (s, per) = (e.stats(), e.lookups() as f64);
    let (l, c) = (s.lookups - before.lookups, s.cold - before.cold);
    let guesses = format!(", {:.2} tokens per pass ({} of {} guesses right)", n as f64 / (s.passes - before.passes).max(1) as f64, s.right - before.right, s.guesses - before.guesses);
    if e.all_experts() == 0 { return format!("{:.1} tok/s, {:.2} ms per pass{guesses}", n as f64 / secs, secs * 1000.0 / (s.passes - before.passes).max(1) as f64); }
    format!("{:.1} tok/s, {:.1}% of experts in VRAM, {:.1} cold per token, CPU {:.2} ms per token, {} swaps", n as f64 / secs, 100.0 * (1.0 - c as f64 / l.max(1) as f64),
        c as f64 / (l.max(1) as f64 / per), (s.cpu_us - before.cpu_us) as f64 / 1000.0 / (l.max(1) as f64 / per), s.swaps - before.swaps) + &if s.ssd > before.ssd { format!(", {:.2} from the SSD per token ({:.2} ms)", (s.ssd - before.ssd) as f64 / (l.max(1) as f64 / per), (s.ssd_us - before.ssd_us) as f64 / 1e3 / (l.max(1) as f64 / per)) } else { String::new() }
        + &guesses
}

/// One question to Muse, DeepSeek, Gemma, Hy4 or Qwen3.8-Flash-Next.
fn ask(tk: &tok::Tokenizer, system: Option<&str>, effort: &str, text: &str, picture: Option<std::sync::Arc<picture::Picture>>) -> Result<prompt::Prompt, String> {
    let m = |r: &str, t: &str| format!("{{\"role\":\"{r}\",\"content\":{}}}", json::q(t));
    let user = if picture.is_some() { format!("{{\"role\":\"user\",\"content\":[{{\"type\":\"image\",\"image\":\"\"}},{}]}}", json::q(text)) } else { m("user", text) };
    let b = format!("{{\"reasoning_effort\":{},\"messages\":[{}{user}]}}", json::q(effort), system.map_or(String::new(), |s| m("system", s) + ","));
    prompt::build(&json::J::parse(&b)?, tk, &prompt::Memory::default(), Some(&|_: &str| picture.clone().ok_or("no picture".to_string())))
}

fn chat(a: &Args) -> Result<(), String> {
    let mut text = a.pos.get(1).ok_or("chat needs a text")?.clone();
    if let Some(f) = a.str("file") { text = format!("{}\n\n{text}", std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?); }
    let mut sp = a.sampling()?;
    let (mut e, tk) = load(a)?;
    let (temp, top_p, min_p, top_k) = prompt::advised(tk.family, !matches!(a.str("effort"), Some("none" | "off")));
    (sp.temp, sp.top_p, sp.min_p, sp.top_k) = (a.num("temp", temp as f32)?, a.num("top-p", top_p as f32)?, a.num("min-p", min_p as f32)?, a.num("top-k", top_k as i32)?);
    let ids = if matches!(tk.family, tok::Family::Muse | tok::Family::Gemma) {
        let pic = match a.str("picture") { None => None, Some(f) => Some(std::sync::Arc::new(picture::Picture::new(picture::Kind::for_model(tk.family), 1, &picture::open(&std::fs::read(f).map_err(|e| format!("{f}: {e}"))?)?)?)) };
        let q = ask(&tk, a.str("system"), a.str("effort").unwrap_or("xhigh"), &text, pic)?;
        if !q.pictures.is_empty() { e.open_eyes(eyes_file(a).as_deref(), &q.pictures)?; e.set_pictures(q.pictures); }
        q.ids
    } else if tk.family == tok::Family::DeepSeek {
        let pic = match a.str("picture") { None => None, Some(f) => Some(std::sync::Arc::new(picture::Picture::new(picture::Kind::Deep, 1, &picture::open(&std::fs::read(f).map_err(|e| format!("{f}: {e}"))?)?)?)) };
        let q = ask(&tk, a.str("system"), a.str("effort").unwrap_or("high"), &text, pic)?;
        if !q.pictures.is_empty() { e.open_eyes(eyes_file(a).as_deref(), &q.pictures)?; e.set_pictures(q.pictures); }
        q.ids
    } else if tk.family == tok::Family::Hy4 {
        if a.str("temp").is_none() { sp.temp = 0.9; }
        if a.str("top-p").is_none() { sp.top_p = 1.0; }
        if a.str("min-p").is_none() { sp.min_p = 0.0; }
        let pic = match a.str("picture") { None => None, Some(f) => Some(std::sync::Arc::new(picture::Picture::new(picture::Kind::Hy, 1, &picture::open(&std::fs::read(f).map_err(|e| format!("{f}: {e}"))?)?)?)) };
        let q = ask(&tk, a.str("system"), a.str("effort").unwrap_or("high"), &text, pic)?;
        if !q.pictures.is_empty() { e.open_eyes(eyes_file(a).as_deref(), &q.pictures)?; e.set_pictures(q.pictures); }
        q.ids
    } else if tk.family == tok::Family::Qwen {
        let pic = match a.str("picture") { None => None, Some(f) => Some(std::sync::Arc::new(picture::Picture::new(picture::Kind::Qwen, 1, &picture::open(&std::fs::read(f).map_err(|e| format!("{f}: {e}"))?)?)?)) };
        let (ids, at) = if tk.next || tk.agnes { let q = ask(&tk, a.str("system"), a.str("effort").unwrap_or("xhigh"), &text, pic.clone())?; (q.ids, q.pictures.first().map_or(0, |p| p.0)) } else { prompt::qwen_chat(&tk, a.str("system"), a.str("effort").unwrap_or("high"), &text, pic.as_deref())? };
        if let Some(p) = pic {
            let all = vec![(at, p)];
            e.open_eyes(eyes_file(a).as_deref(), &all)?;
            e.set_pictures(all);
        }
        ids
    } else {
        let mut ids = vec![tok::BOS];
        if let Some(s) = a.str("system") { ids.push(tok::SYS); ids.extend(tk.encode(s)); ids.push(tok::SYS_END); }
        let eff = a.str("effort").unwrap_or("low");
        if eff != "none" { ids.push(tok::SETTINGS); ids.extend(tk.encode(&format!("{{\"reasoning_effort\": \"{eff}\"}}"))); ids.push(tok::SETTINGS_END); }
        ids.push(tok::INST);
        if let Some(f) = a.str("picture") {
            let p = std::sync::Arc::new(picture::Picture::new(picture::Kind::Nemo, 1, &picture::open(&std::fs::read(f).map_err(|e| format!("{f}: {e}"))?)?)?);
            let all = vec![(ids.len(), p.clone())];
            e.open_eyes(eyes_file(a).as_deref(), &all)?;
            e.set_pictures(all);
            ids.extend(p.ids());
            ids.push(tok::IMG_END);
        }
        ids.extend(tk.encode(&text)); ids.push(tok::INST_END);
        if eff == "none" { ids.extend([tok::THINK, tok::THINK_END]); }
        ids
    };
    let t = Instant::now();
    e.prepare(&ids)?;
    let tp = t.elapsed().as_secs_f64();
    let before = e.stats();
    let (mut n, mut first) = (0usize, 0.0);
    let t = Instant::now();
    e.generate(*ids.last().unwrap(), a.num("n", 2048)?, &sp, None, &mut |id| {
        if n == 0 { first = t.elapsed().as_secs_f64(); }
        n += 1;
        if tk.over(id) { return false; }
        let mut o = std::io::stdout().lock();
        let _ = o.write_all(tk.bytes(id));
        let _ = o.flush();
        true
    });
    let dt = t.elapsed().as_secs_f64() - first;
    eprintln!("\n\nread {} tokens in {tp:.2} s | wrote {n}: {}", ids.len(), report(&*e, before, n.saturating_sub(1), dt));
    if a.str("verify").is_some() {
        let mut all = ids.clone();
        all.extend(e.tokens()[ids.len()..].iter().take(12));
        println!("\n\n{}", both_paths(&mut *e, &all, ids.len() - 1)?);
    }
    if let Some(f) = a.str("save-ids") {
        let all: Vec<String> = ids.iter().chain(&e.tokens()[ids.len().min(e.tokens().len())..]).map(|x| x.to_string()).collect();
        std::fs::write(f, all.join("\n")).map_err(|e| format!("{f}: {e}"))?;
        eprintln!("{} prompt tokens + {} answer tokens saved to {f}", ids.len(), all.len() - ids.len());
    }
    Ok(())
}

/// Real text for tests: this program's own source code.
const SAMPLE: [&str; 5] = [include_str!("engine.rs"), include_str!("nemochonk/graph.rs"), include_str!("nemochonk/model.rs"), include_str!("server.rs"), include_str!("grammar.rs")];

fn bench(a: &Args) -> Result<(), String> {
    let (pp, tg, rounds) = (a.num("pp", 4096usize)?, a.num("tg", 256usize)?, a.num("rounds", 3usize)?);
    let needed = pp.checked_add(tg).ok_or("--pp plus --tg is too large")?;
    let mut sp = a.sampling()?;
    sp.temp = a.num("temp", 0.0)?;
    sp.seed = a.num("seed", 1)?;
    let (mut e, tk) = load(a)?;
    let limit = e.max_ctx();
    if needed > limit {
        return Err(format!("benchmark requests {needed} tokens but only {limit} fit; reduce --pp or --tg, or increase the available context"));
    }
    // Real text, so that expert choice is realistic: a file, or this program's own source code.
    let text = match a.str("text") { Some(f) => std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?, None => SAMPLE.concat() };
    let mut ids = tk.encode(&text);
    while ids.len() < pp * rounds { ids.extend_from_within(..); }
    for r in 0..rounds {
        let mut p = vec![tk.first()];
        p.extend(&ids[r * pp..(r + 1) * pp]);
        e.reset();
        *e.times() = [0.0; 6];
        let t = Instant::now();
        e.prepare(&p)?;
        let s = t.elapsed().as_secs_f64();
        let x = *e.times();
        println!("round {}: read {pp} tokens in {s:.3} s = {:.0} tok/s  (waiting {:.2}, planning {:.2}, CPU {:.2}, end {:.2} s)", r + 1, pp as f64 / s, x[0], x[1], x[2], x[4]);
        if tg == 0 { continue; }
        let before = e.stats();
        let (mut n, mut first) = (0, 0.0);
        let t = Instant::now();
        let mut out = vec![];
        e.generate(p[pp], tg, &sp, None, &mut |x| { n += 1; out.push(x); if n == 1 { first = t.elapsed().as_secs_f64(); } true });
        if n == 0 {
            return Err("benchmark generated no tokens; check the available context".into());
        }
        println!("         wrote {n} tokens: {}", report(&*e, before, n - 1, t.elapsed().as_secs_f64() - first));
        if let Some(f) = a.str("save") { std::fs::write(format!("{f}.{r}"), out.iter().map(|x| x.to_string()).collect::<Vec<_>>().join("\n")).map_err(|e| e.to_string())?; }
    }
    if a.str("timeline").is_some() { e.timeline(); }
    experts_whole(&mut *e)
}
/// With PYROCLAST_SUMS set: whether all experts still have the bytes of the file.
fn experts_whole(e: &mut dyn run::Engine) -> Result<(), String> {
    if std::env::var_os("PYROCLAST_SUMS").is_some() { println!("{}", e.verify_experts()?); }
    Ok(())
}

/// For checks: --picture FILE stands where `ids` have stand-ins for it already, or else after the 30th token.
fn with_picture(a: &Args, e: &mut dyn run::Engine, tk: &tok::Tokenizer, ids: &mut Vec<u32>) -> Result<(), String> {
    let Some(f) = a.str("picture") else { return Ok(()) };
    let kind = picture::Kind::for_model(tk.family);
    let p = std::sync::Arc::new(picture::Picture::new(kind, 1, &picture::open(&std::fs::read(f).map_err(|e| format!("{f}: {e}"))?)?)?);
    let at = ids.iter().position(|i| i >> 31 == 1).unwrap_or_else(|| { let at = ids.len().min(30); ids.splice(at..at, p.ids()); at });
    let all = vec![(at, p.clone())];
    e.open_eyes(eyes_file(a).as_deref(), &all)?;
    e.set_pictures(all);
    e.prepare(&ids[..(at + p.tokens() + 1).min(ids.len())])?; // reads the picture
    e.reset();
    eprintln!("picture: tokens {at} to {}", at + p.tokens() - 1);
    Ok(())
}

/// The logits of DeepSeek's plain f64 calculation, in the same form as `logits`.
fn plain(a: &Args) -> Result<(), String> {
    let f = a.str("ids").ok_or("--ids FILE is needed")?;
    let ids: Vec<u32> = std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?.split([',', '\n', '\r', ' ']).filter(|x| !x.is_empty()).map(|x| x.parse().map_err(|_| format!("bad id {x}"))).collect::<Result<_, _>>()?;
    let out = a.str("out").ok_or("--out FILE is needed")?;
    let mut g = gguf::Gguf::open(&model_dir(a)?)?;
    if let Some(p) = gguf::table_near(&g.dir, table_kinds(&g)) { other_table(&mut g, &p.to_string_lossy())?; }
    let rows = deepseek::whole::run(&g, &ids, a.num("layers", 40)?)?;
    std::fs::write(out, rows.concat().iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).map_err(|e| format!("{out}: {e}"))
}

fn logits(a: &Args) -> Result<(), String> {
    let f = a.str("ids").ok_or("--ids FILE is needed")?;
    let mut ids: Vec<u32> = std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?.split([',', '\n', '\r', ' ']).filter(|x| !x.is_empty()).map(|x| x.parse().map_err(|_| format!("bad id {x}"))).collect::<Result<_, _>>()?;
    let from: usize = a.num("from", 0)?;
    let out = a.str("out").ok_or("--out FILE is needed")?;
    let (mut e, tk) = load(a)?;
    with_picture(a, &mut *e, &tk, &mut ids)?;
    for mode in ["decode", "prefill"] {
        if a.str("mode").is_some_and(|m| m != mode) { continue; }
        let f = format!("{out}.{mode}");
        let mut w = std::io::BufWriter::with_capacity(8 << 20, std::fs::File::create(&f).map_err(|e| format!("{f}: {e}"))?);
        let mut n = 0usize;
        let mut sink = |l: &[f32]| { let b = unsafe { std::slice::from_raw_parts(l.as_ptr() as *const u8, l.len() * 4) }; w.write_all(b).expect("writing logits"); n += 1; };
        e.reset();
        if mode == "prefill" { e.prefill_logits(&ids, from, &mut sink); }
        else { if from > 0 { e.prefill(&ids[..from]); } e.feed(&ids[from..], 1, Some(&mut sink)); }
        eprintln!("{n} rows of {} logits in {f}", tk.len());
    }
    Ok(())
}

/// KL divergence of two rows of logits, and whether both prefer the same token.
fn kl(a: &[f32], b: &[f32]) -> (f64, bool) {
    let soft = |x: &[f32]| {
        let m = x.iter().copied().fold(f32::MIN, f32::max) as f64;
        let z = x.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln();
        x.iter().map(|&v| v as f64 - m - z).collect::<Vec<f64>>()
    };
    let best = |x: &[f32]| (0..x.len()).max_by(|&i, &j| x[i].total_cmp(&x[j]));
    let (p, q) = (soft(a), soft(b));
    (p.iter().zip(&q).map(|(p, q)| p.exp() * (p - q)).sum(), best(a) == best(b))
}

/// Runs ids[from..] through both paths from the same checkpoint: decode (one by one) and prefill (as a block).
fn both_paths(e: &mut dyn Engine, ids: &[u32], from: usize) -> Result<String, String> {
    let (mut x, mut y) = (vec![], vec![]);
    let n = ids.len() - from;
    e.prepare(&ids[..from + 1])?;
    e.feed(&ids[from..], 1, Some(&mut |l| y.push(l.to_vec())));
    let mut sizes = vec![];
    for t in 2..=e.widest() {
        let mut z = vec![];
        e.prepare(&ids[..from + 1])?;
        e.feed(&ids[from..], t, Some(&mut |l| z.push(l.to_vec())));
        let same = y.iter().zip(&z).filter(|(a, b)| a == b).count();
        sizes.push(if same == n { format!("{t}: yes") } else { format!("{t}: NO, {same}/{n}, worst KL {:.1e}", y.iter().zip(&z).map(|(a, b)| kl(a, b).0).fold(0.0, f64::max)) });
    }
    let ix = e.verify_indexer().unwrap_or_else(|x| format!("WRONG: {x}"));
    e.prepare(&ids[..from + 1])?;
    e.prefill_logits(&ids[from..], 0, &mut |l| x.push(l.to_vec()));
    let r: Vec<(f64, bool)> = x.iter().zip(&y).map(|(a, b)| kl(a, b)).collect();
    Ok(format!("position {from:6}: mean KL {:.6}, worst {:.6}, same best token {}/{n}\n  identical to the last bit, by tokens per pass: {}\n  indexer: {ix}", r.iter().map(|x| x.0).sum::<f64>() / n as f64, r.iter().map(|x| x.0).fold(0.0, f64::max), r.iter().filter(|x| x.1).count(), sizes.join(", ")))
}
fn check(a: &Args) -> Result<(), String> {
    let text = match a.str("text") { Some(f) => std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?, None => SAMPLE.concat() };
    let at = a.str("at").unwrap_or("1,60,1500,2040,2200,3000,5000");
    let n: usize = a.num("n", 12)?;
    let (mut e, tk) = load(a)?;
    let mut ids = vec![tk.first()];
    ids.extend(tk.encode(&text));
    with_picture(a, &mut *e, &tk, &mut ids)?;
    for f in at.split(',') {
        let from: usize = f.trim().parse().map_err(|_| format!("--at: '{f}' is not a position"))?;
        while ids.len() < from + n { ids.extend_from_within(1..); }
        e.reset();
        println!("{}", both_paths(&mut *e, &ids[..from + n], from)?);
    }
    e.reset();
    println!("drawing: {}", e.verify_sampler().unwrap_or_else(|x| format!("WRONG: {x}")));
    let faults = e.verify_faults(&ids[..ids.len().min(1500)]).unwrap_or_else(|x| format!("WRONG: {x}"));
    if !faults.is_empty() { println!("answers that must be broken off: {faults}"); }
    e.reset();
    if e.opt().park > 0 {
        let n = (e.max_ctx() - 1).min(21_000);
        while ids.len() < n { ids.extend_from_within(1..); }
        e.prefill(&ids[..n]);
        println!("a chat to a file and back: {}", keep::there_and_back(&mut *e).unwrap_or_else(|x| format!("WRONG: {x}")));
    }
    Ok(())
}

/// Does guessing change the text? Writes the same continuation again and again from one saved state: without guesses, without
/// guesses once more (the control), and with guesses.
/// With --slots: as many chats as there are slots, of different lengths and with different ways to draw, each alone (twice) and then all at
/// once. The experts stay where they are, because the card and the processor round differently.
fn same_chats(e: &mut dyn run::Engine, ids: &[u32], start: u32, n: usize) -> Result<(), String> {
    let k = e.slots();
    e.opt().swaps = 0;
    // different beginnings; the longest are past the point from which attention chooses what it looks at
    let prompts: Vec<Vec<u32>> = (0..k).map(|i| { let len = [1000, 2600, 1023, 4100, 1700, 3000, 1300, 2047][i % 8].min(ids.len() / 2); let from = i * 311 % (ids.len() - len); std::iter::once(start).chain(ids[from..from + len].iter().copied()).collect() }).collect();
    let draws: Vec<Sampling> = (0..k).map(|i| { let (temp, top_p, top_k, repeat) = [(0.0, 1.0, 0, 1.0), (0.7, 0.95, 0, 1.0), (1.0, 1.0, 0, 1.0), (0.8, 0.9, 40, 1.1)][i % 4]; Sampling { temp, top_p, min_p: 0.0, top_k, seed: 7 + i as u64, penalty: run::Penalty { repeat, ..Default::default() } } }).collect();
    let read = |e: &mut dyn run::Engine, i: usize, busy: &[usize]| -> Result<usize, String> {
        let (slot, _) = e.seat(&prompts[i], &[], busy).ok_or("no room for all these chats at once")?;
        while !e.read(&prompts[i], 2048)?.2 { if !e.settle(&[busy, &[slot]].concat()).contains(&slot) { return Err("no room for all these chats at once".into()); } e.select(slot); }
        Ok(slot)
    };
    // the first time only fills the slots, so that every later run begins in the same way
    let mut slots = vec![];
    for i in 0..k { let s = read(e, i, &slots)?; slots.push(s); }
    let write = |e: &mut dyn run::Engine, who: &[usize]| -> Result<(Vec<Vec<u32>>, f64), String> {
        for &i in who { let others: Vec<usize> = who.iter().map(|&j| slots[j]).filter(|&s| s != slots[i]).collect(); if read(e, i, &others)? != slots[i] { return Err(format!("chat {i} went to another slot")); } }
        let mut out = vec![vec![]; k];
        let mut left = who.to_vec();
        for &i in who { e.select(slots[i]); e.begin(*prompts[i].last().unwrap(), n, &draws[i]); }
        let t = Instant::now();
        while !left.is_empty() {
            let mut takers: Vec<_> = out.iter_mut().enumerate().filter(|(i, _)| left.contains(i)).map(|(i, o)| (i, move |x: u32| { o.push(x); true })).collect();
            let mut pens: Vec<run::Pen> = takers.iter_mut().map(|(i, f)| run::Pen { slot: slots[*i], rules: None, f, over: false }).collect();
            e.write(&mut pens);
            let over: Vec<usize> = pens.iter().filter(|p| p.over).map(|p| p.slot).collect();
            for &s in &over { e.finish(s); }
            left.retain(|&i| !over.contains(&slots[i]));
        }
        Ok((out, t.elapsed().as_secs_f64()))
    };
    let one = |e: &mut dyn run::Engine| -> Result<(Vec<Vec<u32>>, f64), String> { let (mut all, mut t) = (vec![], 0.0); for i in 0..k { let (mut o, s) = write(e, &[i])?; all.push(std::mem::take(&mut o[i])); t += s; } Ok((all, t)) };
    let (alone, t1) = one(e)?;
    let (again, _) = one(e)?;
    let (all, t2) = write(e, &(0..k).collect::<Vec<_>>())?;
    let eq = |x: &[u32], y: &[u32]| x.iter().zip(y).take_while(|(a, b)| a == b).count();
    let mut bad = 0;
    for i in 0..k {
        let (c, g) = (eq(&alone[i], &again[i]), eq(&alone[i], &all[i]));
        bad += (g < n) as usize;
        println!("chat {i}, {} tokens, temperature {}: control {c}/{n} identical, beside {} others {g}/{n} identical", prompts[i].len(), draws[i].temp, k - 1);
    }
    println!("{k} chats one after another {:.0} tok/s, at once {:.0} tok/s", (n * k) as f64 / t1, (n * k) as f64 / t2);
    let bits = e.verify_chats()?;
    if !bits.is_empty() { println!("{bits}"); }
    if bad > 0 { Err(format!("{bad} of {k} chats got another text")) } else { Ok(()) }
}
fn same(a: &Args) -> Result<(), String> {
    let text = match a.str("text") { Some(f) => std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?, None => SAMPLE.concat() };
    let (at, n, swaps): (String, usize, usize) = (a.str("at").unwrap_or("900,5000").into(), a.num("n", 200)?, a.num("swaps", 0)?);
    let (mut e, tk) = load(a)?;
    let (ids, start) = (tk.encode(&text), tk.first());
    // --json any: the text must be a JSON object, which the model has no mind to write here, so the rules get much to do
    if e.slots() > 1 { return same_chats(&mut *e, &ids, start, n); }
    let words = a.str("json").map(|_| std::sync::Arc::new(grammar::Words::new(std::sync::Arc::new(tk))));
    for f in at.split(',') {
        let from: usize = f.trim().parse().map_err(|_| format!("--at: '{f}' is not a position"))?;
        let mut p = vec![start];
        p.extend(&ids[from..2 * from]);
        e.reset();
        e.prepare(&p)?;
        for temp in [0.0, 0.7, 1.0] {
            let sp = Sampling { temp, top_p: if temp == 1.0 { 1.0 } else { 0.95 }, min_p: 0.005, top_k: 0, seed: 7, penalty: a.sampling()?.penalty };
            let mut runs: Vec<(Vec<u32>, f64, Stats)> = vec![];
            for guess in [0, 0, 3] {
                e.opt().guess = guess;
                e.opt().swaps = swaps;
                e.prepare(&p)?;
                let mut rules = words.as_ref().map(|w| grammar::Rules::new(None, w.clone(), false, false)).transpose()?;
                let before = e.stats();
                let mut out = vec![];
                let t = Instant::now();
                e.generate(p[from], n, &sp, rules.as_mut(), &mut |x| { out.push(x); true });
                let mut s = e.stats();
                s.passes -= before.passes;
                s.right -= before.right;
                runs.push((out, t.elapsed().as_secs_f64(), s));
            }
            let eq = |x: &[u32], y: &[u32]| x.iter().zip(y).take_while(|(a, b)| a == b).count();
            let mark = runs[0].0.iter().fold(0xCBF2_9CE4_8422_2325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100_0000_01B3)); // to compare two builds
            println!("prompt {from}, temperature {temp}, text {:08x}: control {}/{n} identical, guessed {}/{n} identical ({} passes, {} guesses right, {:.0} against {:.0} tok/s)",
                mark as u32, eq(&runs[0].0, &runs[1].0), eq(&runs[0].0, &runs[2].0), runs[2].2.passes, runs[2].2.right, n as f64 / runs[2].1, n as f64 / runs[1].1);
        }
        experts_whole(&mut *e)?;
    }
    Ok(())
}

/// Writing speed in ordinary chats for several values of one setting: --set bar|memory|swaps|guess --to 0.2,0.3
fn tune(a: &Args) -> Result<(), String> {
    const CHATS: [&str; 4] = ["Explain to a curious teenager why the sky is blue and sunsets are red, then write a short story about a lighthouse keeper.",
        "Write a complete, well commented Python module with an LRU cache class, a TTL cache class, and unit tests for both.",
        "What are the trade-offs between PostgreSQL and SQLite for a small web shop? Give a recommendation and a migration plan.",
        "Schreibe eine ausfuehrliche Anleitung, wie man einen Gemuesegarten im ersten Jahr anlegt."];
    let (what, to) = (a.str("set").unwrap_or("bar").to_string(), a.str("to").unwrap_or("0.25").to_string());
    let n: usize = a.num("n", 350)?;
    let (mut e, tk) = load(a)?;
    for v in to.split(',') {
        let (what, v) = v.split_once('=').unwrap_or((&what, v)); // "--to memory=80,swaps=8" mixes settings
        let x: f32 = v.parse().map_err(|_| format!("--to: '{v}' is not a number"))?;
        match what { "bar" => e.opt().bar = x, "memory" => e.set_memory(x), "swaps" => e.opt().swaps = x as usize, "guess" => e.opt().guess = x as usize, "copy" => e.opt().copy = x as usize, _ => return Err(format!("--set {what}: unknown setting")) }
        let (mut line, mut all, mut spent, start) = (String::new(), 0.0, 0.0, e.stats());
        for (i, c) in CHATS.iter().enumerate() {
            let ids = if tk.next || tk.agnes || matches!(tk.family, tok::Family::Muse | tok::Family::DeepSeek | tok::Family::Gemma | tok::Family::Hy4) { ask(&tk, None, "low", c, None)?.ids } else if tk.family == tok::Family::Qwen { prompt::qwen_chat(&tk, None, "low", c, None)?.0 } else {
                let mut ids = vec![tok::BOS, tok::SETTINGS];
                ids.extend(tk.encode("{\"reasoning_effort\": \"low\"}"));
                ids.extend([tok::SETTINGS_END, tok::INST]);
                ids.extend(tk.encode(c));
                ids.push(tok::INST_END);
                ids
            };
            e.reset();
            e.prepare(&ids)?;
            let (t, mut k) = (Instant::now(), 0);
            e.generate(*ids.last().unwrap(), n, &Sampling { temp: 0.7, top_p: 0.95, min_p: 0.005, top_k: 0, seed: 11 + i as u64, penalty: Penalty::default() }, None, &mut |t| { k += 1; t != tk.c.eos });
            let s = t.elapsed().as_secs_f64();
            all += s / k as f64; spent += s;
            line += &format!(" {:6.1}", k as f64 / s);
        }
        let s = e.stats();
        println!("{what} {v:>5}:{line}  | mean {:.1} tok/s | {:.2} tokens per pass, {:.0}% right, {:.1}% of experts in VRAM, per pass {:.1} swaps, {:.1} cold, {:.1} read from RAM, {:.1} from the SSD, a pass takes {:.1} ms: CPU {:.2}, of that waiting for the SSD {:.2}", CHATS.len() as f64 / all, 1.0 + (s.right - start.right) as f64 / (s.passes - start.passes) as f64,
            100.0 * (s.right - start.right) as f64 / (s.guesses - start.guesses).max(1) as f64, 100.0 * (1.0 - (s.cold - start.cold) as f64 / (s.lookups - start.lookups) as f64),
            (s.swaps - start.swaps) as f64 / (s.passes - start.passes) as f64, (s.cold - start.cold) as f64 / (s.passes - start.passes) as f64, (s.reads - start.reads) as f64 / (s.passes - start.passes) as f64, (s.ssd - start.ssd) as f64 / (s.passes - start.passes) as f64, spent * 1e3 / (s.passes - start.passes) as f64, (s.cpu_us - start.cpu_us) as f64 / 1e3 / (s.passes - start.passes) as f64, (s.ssd_us - start.ssd_us) as f64 / 1e3 / (s.passes - start.passes) as f64);
    }
    println!("trust by position and confidence: {}", e.trust());
    experts_whole(&mut *e)
}

/// What the server calls the model: its file's name without the part number.
fn served_name(a: &Args) -> Result<String, String> {
    let m = model_dir(a)?;
    let file = |p: &std::path::Path| p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let mut names: Vec<String> = if m.is_dir() { std::fs::read_dir(&m).map_err(|e| format!("{}: {e}", m.display()))?.filter_map(|e| e.ok()).map(|e| file(&e.path())).filter(|n| n.ends_with(".gguf") && !gguf::is_companion(n)).collect() } else { vec![file(&m)] };
    names.sort();
    // the first part of a model comes before anything that lies beside it, such as its word table
    let n = names.iter().find(|n| n.contains("-00001-of-")).or(names.first()).map_or("model", |n| n.trim_end_matches(".gguf"));
    Ok(n.split_once("-00001-of-").map_or(n, |x| x.0).to_string())
}

fn tailscale_name(status: &str) -> Result<String, String> {
    let status = json::J::parse(status)?;
    if status.get("BackendState").and_then(json::J::str) != Some("Running") {
        return Err("Tailscale is not connected".into());
    }
    let name = status.get("Self").and_then(|n| n.get("DNSName")).and_then(json::J::str)
        .unwrap_or("").trim_end_matches('.');
    if name.is_empty() || name.split('.').any(|label| label.is_empty() || !label.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')) {
        return Err("Tailscale has no valid MagicDNS name".into());
    }
    Ok(name.to_ascii_lowercase())
}

fn tailscale_host(mode: Option<&str>) -> Result<Option<String>, String> {
    match mode {
        None | Some("off") => return Ok(None),
        Some("on") => {}
        _ => return Err("--tailscale expects on or off".into()),
    }
    let output = std::process::Command::new("tailscale").args(["status", "--json"]).output()
        .map_err(|e| format!("cannot run tailscale status: {e}"))?;
    if !output.status.success() { return Err("tailscale status failed".into()); }
    tailscale_name(&String::from_utf8_lossy(&output.stdout)).map(Some)
}

#[test]
fn tailscale_discovery() {
    assert_eq!(tailscale_host(None).unwrap(), None);
    assert_eq!(tailscale_host(Some("off")).unwrap(), None);
    assert!(tailscale_host(Some("yes")).is_err());
    let ok = r#"{"BackendState":"Running","Self":{"DNSName":"Node.Example."}}"#;
    assert_eq!(tailscale_name(ok).unwrap(), "node.example");
    for bad in ["", ".", "https://node.example", "a,b", "node:443"] {
        assert!(tailscale_name(&ok.replace("Node.Example.", bad)).is_err());
    }
    assert!(tailscale_name(&ok.replace("Running", "Stopped")).is_err());
    assert!(tailscale_name(r#"{"BackendState":"Running"}"#).is_err());
}

/// --temp, --top-p, --min-p and --top-k: how words are drawn if a request does not say.
fn drawn(a: &Args) -> Result<server::Drawn, String> {
    let one = |k: &str, most: f64| a.str(k).map(|_| a.num(k, 0.0f64).and_then(|x| if (0.0..=most).contains(&x) { Ok(x) } else { Err(format!("--{k} {x}: it is a number from 0 to {most}")) })).transpose();
    Ok(server::Drawn { temp: one("temp", 10.0)?, top_p: one("top-p", 1.0)?, min_p: one("min-p", 1.0)?, top_k: one("top-k", 1e9)? })
}
#[test]
fn ui_may_stand_alone() {
    let of = |t: &str| Args::parse(t.split(' ').map(String::from)).unwrap();
    for (t, ui, port) in [("serve --ui", Some("on"), None), ("serve --ui --port 8080", Some("on"), Some("8080")), ("serve --port 8080 --ui off", Some("off"), Some("8080")), ("serve --ui on --port 1", Some("on"), Some("1")), ("serve", None, None)] {
        let a = of(t);
        assert_eq!((a.str("ui"), a.str("port"), a.pos.len()), (ui, port, 1), "{t}");
    }
    let a = of("serve --ui --router --port 1");
    assert_eq!((a.str("ui"), a.str("router"), a.str("port")), (Some("on"), Some("on"), Some("1")));
    assert!(serve(&of("serve --router")).unwrap_err().contains("--ui"));
    assert!(serve(&of("serve --unload-after 5")).unwrap_err().contains("--ui"));
    assert!(Args::parse(["serve".to_string(), "--port".into()].into_iter()).is_err());
}

#[test]
fn arguments_are_validated() {
    let parse = |s: &str| Args::parse(s.split_whitespace().map(str::to_owned));
    assert!(parse("serve --garbobingabonga 0.67").err().unwrap().contains("unknown option"));
    assert!(parse("serve --port").err().unwrap().contains("needs a value"));
    assert!(parse("serve --port --ui").err().unwrap().contains("needs a value"));
    assert!(parse("serve --ctx nope").err().unwrap().contains("not a valid integer"));
    assert!(parse("serve --ctx 1.5").err().unwrap().contains("not a valid integer"));
    assert!(parse("serve --temp nope").err().unwrap().contains("not a valid number"));
    assert!(parse("serve --ssd maybe").err().unwrap().contains("auto, on or off"));
    assert!(parse("serve --ui maybe").err().unwrap().contains("expects on or off"));
    assert!(parse("serve --prefill-cpu-cost 0").err().unwrap().contains("positive and finite"));
    assert!(parse("serve --keep-idle 0").err().unwrap().contains("above 0"));
    assert!(parse("serve --progress -1").err().unwrap().contains("or 0"));
    assert!(parse("serve --port 8083 --ctx 65536 --draft off --eyes off --ui on").is_ok());
    assert!(parse("bench --pp 4096 --tg 256 --rounds 3").is_ok());
    assert!(parse("logits --ids x --from 0 --out y --mode decode").is_ok());
    assert!(parse("tune --set copy --to 1").is_ok());
    assert!(parse("ui --browser off --aside on --engine-port 8083,8082 --models .").is_ok());
    assert!(parse("serve --kv q4 --eyes-memory disk --simd avx2").is_ok());
}

fn serve(a: &Args) -> Result<(), String> {
    let ports: Vec<u16> = a.str("port").unwrap_or("8083,8082").split(',').map(|p| p.trim().parse().map_err(|_| format!("--port: '{p}' is not a port"))).collect::<Result<_, _>>()?;
    let hosts = a.str("hosts").unwrap_or("").split(',').map(|h| h.trim().to_ascii_lowercase()).filter(|h| !h.is_empty()).collect();
    let progress = progress_interval(a)?;
    let lan = match a.str("lan") { None | Some("off") => false, Some("on") => true, Some(x) => return Err(format!("--lan {x}: it is on or off")) };
    let way = server::Way::new(a.str("lan-bind").unwrap_or("0.0.0.0"), a.str("lan-port").map(|_| a.num("lan-port", 0.0f64)).transpose()?, ports[0])?;
    let key = key::Held::of(a)?;
    if let Some(k) = key.get().filter(|_| !server::behind()) { k.warn(); }
    if a.str("router") == Some("on") && a.str("ui") != Some("on") { return Err("--router needs the page as well: serve --ui --router".into()); }
    if a.str("unload-after").is_some() && a.str("ui") != Some("on") { return Err("--unload-after needs the page as well, which loads the model again: serve --ui --unload-after MINUTES".into()); }
    if a.str("ui") == Some("on") { return ui::front(a, &ports, hosts, lan, way, key); }
    let s = server::Server::open(&ports, { model_dir(a)?; family_guess(a).0 }, served_name(a)?, hosts, tailscale_host(a.str("tailscale"))?, a.str("bind").unwrap_or("127.0.0.1"), lan, way, key, drawn(a)?)?;
    // Without the engine nothing can be answered: if one of its threads fails, the whole program ends and says why.
    let old = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |i| { old(i); if !std::thread::current().name().is_some_and(|n| n.starts_with("http")) { std::process::exit(3); } }));
    let turns = server::Turns::parse(a.str("turns").unwrap_or("reading"))?;
    let (keep, files) = (a.num("keep-chats", 0.0f64)?, a.str("slot-save-path").map(PathBuf::from));
    let idle = keep_idle(a)?;
    match a.str("learn").unwrap_or("on") { "on" => habit::ON.store(true, std::sync::atomic::Ordering::Relaxed), "off" => {} x => return Err(format!("--learn {x}: it is on or off")) }
    let (mut e, tk) = load(a)?;
    let x = server::Extras { turns, progress, files: files.is_some(), keeper: keep::Keeper::open(&mut *e, keep, files, idle)?, system_append: system_append(a)? };
    logging::info(format!("listening on http://127.0.0.1:{}/v1", ports[0]));
    let eyes = eyes_file(a).filter(|f| match picture::usable(f, picture::Kind::for_model(tk.family), e.width()) { Ok(()) => true, Err(x) => { logging::warn(format!("no pictures: {x}")); false } });
    s.run(e, tk, eyes, x);
    Ok(())
}

/// --system-append: the text of that file, if there is any.
fn system_append(a: &Args) -> Result<Option<String>, String> {
    let Some(f) = a.str("system-append").filter(|f| *f != "off") else { return Ok(None) };
    let text = std::fs::read_to_string(f).map_err(|e| format!("--system-append {f}: {e}"))?;
    let text = text.trim_start_matches('\u{feff}').replace("\r\n", "\n").trim().to_string();
    logging::info(if text.is_empty() { format!("{f} is empty: nothing is added to the system message") } else { format!("{} bytes of {f} are added to every request's system message", text.len()) });
    Ok(Some(text).filter(|t| !t.is_empty()))
}
fn keep_idle(a: &Args) -> Result<std::time::Duration, String> {
    let secs: f64 = a.num("keep-idle", keep::IDLE.as_secs_f64())?;
    std::time::Duration::try_from_secs_f64(secs).ok().filter(|d| !d.is_zero()).ok_or_else(|| "--keep-idle must be a number of seconds above 0".into())
}

fn progress_interval(a: &Args) -> Result<Option<std::time::Duration>, String> {
    let secs: f64 = a.num("progress", 0.0)?;
    if secs == 0.0 { return Ok(None); }
    std::time::Duration::try_from_secs_f64(secs).ok().filter(|d| !d.is_zero()).map(Some).ok_or_else(|| "--progress must be a number of seconds, or 0".into())
}

#[test]
fn validate_keep_idle() {
    let parse = |s: &str| keep_idle(&Args::parse(s.split_whitespace().map(str::to_owned))?);
    assert_eq!(parse("").unwrap(), std::time::Duration::from_secs(10));
    assert_eq!(parse("--keep-idle 2").unwrap(), std::time::Duration::from_secs(2));
    assert_eq!(parse("--keep-idle 0.5").unwrap(), std::time::Duration::from_millis(500));
    for v in ["0", "-1", "NaN", "inf", "1e300", "bad"] { assert!(parse(&format!("--keep-idle {v}")).is_err()); }
}

#[test]
fn validate_progress_interval() {
    let parse = |s: &str| progress_interval(&Args::parse(s.split_whitespace().map(str::to_owned))?);
    assert_eq!(parse("").unwrap(), None);
    assert_eq!(parse("--progress 0").unwrap(), None);
    assert_eq!(parse("--progress 2").unwrap(), Some(std::time::Duration::from_secs(2)));
    assert_eq!(parse("--progress 0.5").unwrap(), Some(std::time::Duration::from_millis(500)));
    for v in ["-1", "NaN", "inf", "1e300", "bad"] { assert!(parse(&format!("--progress {v}")).is_err()); }
}

fn main() {
    if std::env::args().nth(1).is_some_and(|a| matches!(a.as_str(), "--version" | "-V" | "version")) { return println!("pyroclast {VERSION}"); }
    if std::env::args().nth(1).is_some_and(|a| matches!(a.as_str(), "--help" | "-h" | "help")) { return println!("{USAGE}"); }
    let raw: Vec<String> = std::env::args().skip(1).collect();
    if raw.is_empty() || raw.first().is_some_and(|c| matches!(c.as_str(), "start" | "stop" | "status" | "restart" | "update")) {
        let r = if raw.is_empty() { manage::launch() } else { manage::run(&raw) };
        if let Err(e) = r { eprintln!("{e}"); std::process::exit(1); }
        std::io::stdout().flush().ok();
        std::process::exit(0);
    }
    let serves = std::env::args().nth(1).is_some_and(|a| a == "serve");
    if serves { logging::serving(); }
    let r = Args::parse(std::env::args().skip(1)).inspect(|a| { NEXT_TESTS.store(a.str("model") == Some("flash-next"), std::sync::atomic::Ordering::Relaxed); AGNES_TESTS.store(a.str("model") == Some("agnes"), std::sync::atomic::Ordering::Relaxed); }).and_then(|a| { picture_tokens(&a)?; if let Some(p) = a.str("parts") { gguf::look_also(std::env::split_paths(p).collect()); } Ok(a) }).and_then(|a| match a.pos.first().map(|s| s.as_str()) {
        Some("probe") => gpu_wanted(&a).and_then(probe::run),
        Some("chat") => chat(&a),
        Some("health") => health::run(&a),
        Some("serve") => serve(&a),
        Some("ui") => ui::run(&a),
        Some("prompt") => {
            let tk = tok::Tokenizer::load(&gguf::Gguf::open(&model_dir(&a)?)?)?;
            for f in &a.pos[1..] {
                let r = std::fs::read_to_string(f).map_err(|e| e.to_string()).and_then(|t| json::J::parse(&t)).and_then(|b| prompt::build(&b, &tk, &prompt::Memory::default(), Some(&|u: &str| picture::from_url(picture::Kind::for_model(tk.family), u)))).map_err(|e| format!("{f}: {e}"))?;
                let text: Vec<u8> = r.ids.iter().flat_map(|&i| tk.bytes(i).to_vec()).collect();
                println!("{}", json::q(&String::from_utf8_lossy(&text)));
            }
            Ok(())
        }
        Some("see") => {
            let memory = picture::EyesMemory::parse(a.str("eyes-memory").unwrap_or("auto"))?;
            eyes_file(&a).ok_or("no picture reader found: use --eyes FILE".to_string()).and_then(|f| picture::see(&f, a.pos.get(1).ok_or("see needs a file")?, a.str("out"), gpu_wanted(&a)?, memory))
        }
        Some("bench") => bench(&a),
        Some("logits") => logits(&a),
        Some("plain") => plain(&a),
        Some("check") => check(&a),
        Some("same") => same(&a),
        Some("tune") => tune(&a),
        Some("profile") => load(&a).map(|(mut e, _)| e.profile()),
        Some("replay") => { hip::init(gpu_wanted(&a)?)?; muse::replay::run(a.pos.get(1).ok_or("replay needs a file")?, a.str("out")) }
        Some("attn-test") => { hip::init(gpu_wanted(&a)?)?; let n = |i: usize, d: usize| a.pos.get(i).and_then(|v| v.parse().ok()).unwrap_or(d); here!(attn_test(n(1, 2600), n(2, 64), n(3, 1) == 1, a.str("kv").map_or(Ok(run::Kv::F16), run::Kv::parse)?)) }
        Some("kv-test") => { hip::init(gpu_wanted(&a)?)?; nemochonk::engine::kv_test()?; muse::engine::kv_test()?; here!(kv_test(a.pos.get(1).and_then(|n| n.parse().ok()).unwrap_or(37))) }
        Some("ple-test") => { hip::init(gpu_wanted(&a)?)?; here!(ple_test()) }
        Some("eyes-test") => { hip::init(gpu_wanted(&a)?)?; picture::eyes_test() }
        Some("tiles-test") => { hip::init(gpu_wanted(&a)?)?; nemochonk::engine::tiles_test() }
        Some("low-test") => { hip::init(gpu_wanted(&a)?)?; here!(low_test(a.pos.get(1).and_then(|n| n.parse().ok()).unwrap_or(200))) }
        Some("any-test") => { hip::init(gpu_wanted(&a)?)?; nemochonk::engine::any_test() }
        Some("beside-test") => { hip::init(gpu_wanted(&a)?)?; nemochonk::engine::beside_test() }
        Some("chats-test") => { hip::init(gpu_wanted(&a)?)?; nemochonk::engine::chats_test()?; here!(chats_test()) }
        Some("spill-test") => { hip::init(gpu_wanted(&a)?)?; nemochonk::engine::spill_test()?; here!(spill_test())?; muse::engine::spill_test() }
        Some("choose-test") => { hip::init(gpu_wanted(&a)?)?; here!(choose_test()) }
        Some("search-test") => { hip::init(gpu_wanted(&a)?)?; let p = a.pos.get(1).and_then(|n| n.parse().ok()); for n in p.map_or(vec![1990, 2050, 5003, 16384, 65537, 131070], |p| vec![p]) { here!(search_test(n, a.str("kv").map_or(Ok(run::Kv::F16), run::Kv::parse)?))?; } Ok(()) }
        Some("kq-test") => { hip::init(gpu_wanted(&a)?)?; here!(kq_test()) }
        Some("table-test") => { hip::init(gpu_wanted(&a)?)?; let mut g = gguf::Gguf::open(&model_dir(&a)?)?; if let Some(f) = a.str("ple") { other_table(&mut g, f)?; } here!(table_test(&g)) }
        Some("share-test") => { let (mut e, _) = load(&a)?; println!("{}", e.share_test()?); Ok(()) }
        Some("nv-test") => { hip::init(gpu_wanted(&a)?)?; qwen4::engine::nv_test() }
        Some("deepseek-test") => { hip::init(gpu_wanted(&a)?)?; deepseek::test::run() }
        Some("hy4-test") => { hip::init(gpu_wanted(&a)?)?; hy4::test::run() }
        Some("mix-test") => { hip::init(gpu_wanted(&a)?)?; if a.pos.get(1).is_some_and(|x| x == "speed") { muse::test::speed(a.pos.get(2).map(|x| x.as_str())) } else { muse::test::run(a.pos.get(1).map(|x| x.as_str())) } }
        Some("gemma-test") => { hip::init(gpu_wanted(&a)?)?; gemma::test::run(a.pos.get(1).map(|x| x.as_str()), a.str("kernels"), a.str("shape")) }
        Some("iq-test") => { hip::init(gpu_wanted(&a)?)?; qwen4::engine::iq_test()?; nemochonk::engine::iq_test() }
        Some("gdn-test") => { hip::init(gpu_wanted(&a)?)?; here!(gdn_test(a.pos.get(1).and_then(|n| n.parse().ok()).unwrap_or(37))) }
        Some("tokens") => {
            let tk = tok::Tokenizer::load(&gguf::Gguf::open(&model_dir(&a)?)?)?;
            let text = match a.str("file") { Some(f) => std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?, None => a.pos.get(1).ok_or("tokens needs a text or --file")?.clone() };
            let v: Vec<String> = tk.encode(&text).iter().take(a.num("n", usize::MAX)?).map(|x| x.to_string()).collect();
            println!("{}", v.join(","));
            Ok(())
        }
        // options without a command (for example --port 8091): the page in the foreground
        None => ui::run(&a),
        _ => Err(USAGE.into()),
    });
    if let Err(e) = r { if serves { logging::error(&e) } else { eprintln!("{e}") } std::process::exit(1); }
    // The driver needs seconds to unmap 45 GiB politely; Windows does it at once when the process ends.
    std::io::stdout().flush().ok();
    std::process::exit(0);
}
