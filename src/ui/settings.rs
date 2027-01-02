// The settings page: options for the next start of a model, kept in settings.json. pyroclast.ps1 and pyroclast.sh pass them on too; a test
// makes sure that they know all of them.
use crate::json::{q, J};
use std::path::Path;

/// `who`: the models it is for (n, q, m; f for Qwen3.8-Flash-Next, d for DeepSeek, h for Hy4.1 Flash; x and g for Gemma 4 26B-A4B and 31B). `values`: the first one is Pyroclast's own choice, which is not passed on.
pub struct Opt { pub name: &'static str, pub label: &'static str, pub who: &'static str, pub values: &'static [(&'static str, &'static str)], pub what: &'static str }
const fn o(name: &'static str, label: &'static str, who: &'static str, values: &'static [(&'static str, &'static str)], what: &'static str) -> Opt { Opt { name, label, who, values, what } }
/// Who moves graphics memory to RAM when the card is full.
const MOVER: &str = if cfg!(windows) { "Windows" } else { "the driver" };

/// The one option that is typed, not chosen: names of hosts with commas between them.
const TYPED: &str = "hosts";
/// Its values are the files there are, which only the list of models knows (`Found::loras`).
const FILE: &str = "lora";

pub const OPTIONS: [Opt; 33] = [
    o("ctx", "Longest chat", "nqmfdxgh", &[("", "automatic"), ("16384", "16K tokens"), ("32768", "32K tokens"), ("65536", "64K tokens"), ("98304", "96K tokens"), ("131072", "128K tokens"), ("196608", "192K tokens"), ("262144", "256K tokens"), ("393216", "384K tokens"), ("524288", "512K tokens"), ("786432", "768K tokens"), ("1048576", "1024K tokens")],
        "How long one chat can get. Shorter leaves more room on the card for experts. Your chat program has a limit of its own: it must not be higher than this one."),
    o("kv-spill", "Old chat parts in RAM", "nqmxg", &[("", "off"), ("1", "1 GiB"), ("2", "2 GiB"), ("4", "4 GiB"), ("6", "6 GiB"), ("8", "8 GiB"), ("12", "12 GiB"), ("16", "16 GiB")],
        "Moves the older part of a long chat from the card to RAM, with the same answers. Worth it for very long chats on small cards: they get longer, and reading stays close to resident speed. Writing at long contexts can be slower."),
    o("kv-window", "Chat part on the card", "nqmxg", &[("", "automatic"), ("2", "newest 8K tokens"), ("4", "newest 16K tokens"), ("8", "newest 32K tokens"), ("16", "newest 64K tokens"), ("32", "newest 128K tokens")],
        "Only with old chat parts in RAM: how much of the chat stays on the card. Automatic keeps up to the newest 32K tokens for NemoChonk, Qwen4 and Gemma 4 26B; Muse Glimmer and Gemma 4 31B use the largest power of two that fits. More takes room from the experts, which was slower in every test."),
    o("kv", "Chat memory", "q", &[("", "16-bit, exact"), ("int8", "8-bit, not exact"), ("nvfp4", "4-bit NVFP4, not exact"), ("q4_0", "4-bit Q4_0, not exact")],
        "Fewer bits make room for 1.7 (8-bit) or 2.6 times (4-bit) as long chats, but they round: answers can differ from the exact ones."),
    o("kv", "Chat memory", "n", &[("", "16-bit, exact"), ("int8", "8-bit, balanced"), ("k6v4", "6 and 4-bit, smaller"), ("q4_0", "4-bit, smallest")],
        "How exactly Pyroclast remembers the chat. 16-bit is exact and best if your chats fit. 8-bit makes room for 1.6 times as long chats, 6 and 4-bit for 2.1 times, 4-bit for 2.4 times, but they round: answers can differ a little. In very long chats they also write about 4% faster."),
    o("kv", "Chat memory", "m", &[("", "16-bit, exact"), ("int8", "8-bit, balanced"), ("k6v4", "6 and 4-bit, smaller"), ("q4_0", "4-bit, smallest")],
        "How exactly Pyroclast remembers the chat. 16-bit is exact and best if your chats fit. 8-bit makes room for 1.9 times as long chats, 6 and 4-bit for 2.9 times, 4-bit for 3.6 times, but they round: answers can differ a little. It is no faster."),
    o("kv", "Chat memory", "xg", &[("", "16-bit, exact"), ("int8", "8-bit, balanced"), ("k6v4", "6 and 4-bit, smaller"), ("q4_0", "4-bit, smallest")],
        "How exactly Pyroclast remembers the chat. 16-bit is exact and best if your chats fit. 8-bit makes room for 1.9 times as long chats, 6 and 4-bit for 2.9 times, 4-bit for 3.6 times, but they round: answers can differ a little. It is no faster. Only the 31B is short of room."),
    o("reserve", "Left for other programs", "nqmfdxgh", &[("", "automatic"), ("2", "2 GiB"), ("3", "3 GiB"), ("4", "4 GiB"), ("5", "5 GiB"), ("6", "6 GiB"), ("8", "8 GiB"), ("10", "10 GiB")],
        "Graphics memory that Pyroclast leaves alone. More helps if you play or watch videos meanwhile. Too little, and {MOVER} moves Pyroclast's memory to RAM, which makes everything very slow."),
    o("card", "Graphics memory at most", "nqmxg", &[("", "the whole card"), ("8", "8 GiB"), ("10", "10 GiB"), ("12", "12 GiB"), ("16", "16 GiB"), ("20", "20 GiB")],
        "Uses no more than a card of this size has. For trying out how Pyroclast runs on a smaller card, or for keeping a lot free."),
    o("ram", "RAM at most", "nqfdxh", &[("", "what is free"), ("16", "16 GiB"), ("24", "24 GiB"), ("32", "32 GiB"), ("48", "48 GiB"), ("64", "64 GiB")],
        "How much RAM Pyroclast may use. If that is too little for all experts, some are kept on the card only, or the rarest on the SSD."),
    o("table", "Word table", "q", &[("", "automatic"), ("ram", "in RAM"), ("disk", "on the SSD")],
        "Qwen4 has a large word table, 11 to 20 GiB. On the SSD it takes no RAM, and the answers are the same. Automatic uses the SSD only if RAM is short."),
    o("ssd", "Rarest experts", "nqx", &[("", "automatic"), ("on", "also for longer chats"), ("off", "never on the SSD")],
        "If the experts do not fit into graphics memory and RAM together, the rarest can stay on the SSD, with the same answers. Automatic does that only if the model would not start otherwise. Prompts are then read much slower."),
    o("learn", "Learn from your chats", "nqfdxh", &[("", "on"), ("off", "off")],
        "Only where experts lie on the SSD: Pyroclast counts which experts your chats use and has those in memory first at the next start, so the first answers come faster. It notes these counts only, no words, in its folder expert-use."),
    o("slots", "Agents at once", "nqmxh", &[("", "one"), ("2", "2"), ("3", "3"), ("4", "4"), ("6", "6"), ("8", "8")],
        "How many answers are written at the same time, for programs that run several agents. Each writes slower, all together faster. They share the chat memory; one alone is as fast as ever. Not together with old chat parts in RAM."),
    o("slots", "Agents at once", "g", &[("", "one"), ("2", "2"), ("3", "3"), ("4", "4")],
        "How many answers are written at the same time, for programs that run several agents. Each writes slower, all together faster. Every agent takes 0.8 GiB of graphics memory, and they share the chat memory: with 24 GB there is room for 2, or for more with chat memory in 8 bits. Not together with old chat parts in RAM."),
    o("turns", "While a long prompt is read", "nqmxgh", &[("", "the prompt goes first"), ("even", "equal shares"), ("writing", "answers go first")],
        "Only with several agents. If one brings a long prompt, the others write on in between, but slower. Equal shares let them write faster, answers first faster still, and the prompt then takes longer."),
    o("park", "Other chats kept ready", "nqmxgh", &[("", "automatic (8 GiB)"), ("0", "none"), ("2", "2 GiB"), ("4", "4 GiB"), ("16", "16 GiB"), ("32", "32 GiB")],
        "RAM for chats you left for another one, so that they need not be read again when you come back."),
    o("keep-chats", "Chats kept on the SSD", "nqmxgh", &[("", "off"), ("8", "up to 8 GiB"), ("16", "up to 16 GiB"), ("32", "up to 32 GiB"), ("64", "up to 64 GiB"), ("128", "up to 128 GiB")],
        "Long chats need not be read again after a restart. Pyroclast saves them while it has nothing else to do, in its folder saved-chats, and the oldest go first. The files hold what was said: delete the folder to be rid of them."),
    o("eyes", "Pictures", "nqmfdxgh", &[("", "on"), ("off", "off")],
        "Whether the model can look at pictures. Its picture reader is only loaded when the first one comes, so switching it off gains little."),
    o("temp", "Temperature", "nqmfdxgh", &[("", "automatic"), ("0", "0, always the likeliest word"), ("0.3", "0.3"), ("0.6", "0.6"), ("0.7", "0.7"), ("0.8", "0.8"), ("1", "1.0")],
        "How freely the model picks its words, for programs that do not say it themselves. Automatic takes what the model's makers advise, but 0.7 for NemoChonk: with the 1.0 of its makers it wrote about 8% slower."),
    o("top-p", "Unlikely words", "nqmfdxgh", &[("", "automatic"), ("0.8", "keep the likeliest 80%"), ("0.9", "keep the likeliest 90%"), ("0.95", "keep the likeliest 95%"), ("1", "keep all")],
        "Which words the model may pick from (top-p), for programs that do not say it themselves. Automatic takes what the model's makers advise, but 95% for NemoChonk."),
    o("picture-tokens", "Closeness of pictures", "xg", &[("", "280 tokens"), ("70", "70 tokens, coarse"), ("140", "140 tokens"), ("560", "560 tokens"), ("1120", "1,120 tokens, for small print")],
        "How closely the model looks at a picture. More tokens show smaller print, but take longer to read and more room in the chat."),
    o("draft", "Draft model", "nqmfdxgh", &[("", "on"), ("off", "off")],
        "The small model or head that does the guessing takes graphics memory. Without it more room is left for the model and the chat, but it writes much more slowly."),
    o(FILE, "LoRA adapter", "m", &[("", "none")],
        "A small extra file that changes how the model behaves, for example its style, without replacing it. Put an adapter for Muse Glimmer 1.5 30B, as a .gguf file, into your model folder, and it can be chosen here. Writing gets a little slower with one."),
    o("lora-scale", "Strength of the adapter", "m", &[("", "as it was made"), ("0.25", "a quarter"), ("0.5", "half"), ("0.75", "three quarters"), ("1.25", "a quarter more"), ("1.5", "half more")],
        "Only with a LoRA adapter: how strongly it changes the model. Less helps if the answers get worse with it."),
    o("guess", "Words guessed ahead", "nqmxh", &[("", "automatic"), ("0", "off"), ("1", "1"), ("2", "2"), ("3", "3")],
        "Pyroclast guesses the next words and checks them together. The text stays the same, only the speed changes. Automatic is nearly always fastest."),
    o("guess", "Words guessed ahead", "g", &[("", "automatic (up to 15)"), ("0", "off"), ("3", "up to 3"), ("7", "up to 7")],
        "Pyroclast guesses the next words and checks them together. The text stays the same, only the speed changes. Automatic is nearly always fastest."),
    o("swaps", "Experts swapped at once", "nqxh", &[("", "automatic"), ("0", "none"), ("4", "4"), ("8", "8"), ("16", "16"), ("24", "24"), ("32", "32")],
        "How many experts change places between RAM and the card at a time while Pyroclast writes. More follows a new topic sooner, but keeps the card busier."),
    o("belt", "Batches of swaps", "nqx", &[("", "automatic"), ("1", "1"), ("2", "2"), ("4", "4")],
        "How many batches of experts are on their way to the card at once. Automatic takes 4 where few experts fit on the card, otherwise 1."),
    o("chunk", "Prompt read in pieces of", "nqmxgh", &[("", "automatic"), ("256", "256 tokens"), ("512", "512 tokens"), ("1024", "1,024 tokens"), ("2048", "2,048 tokens"), ("4096", "4,096 tokens"), ("8192", "8,192 tokens"), ("16384", "16,384 tokens")],
        "Large pieces read long prompts fastest. Small ones need less graphics memory while a prompt is read. Muse never takes more than 1,536, Gemma 4 31B no more than 1,024."),
    o("prefill-cpu-cost", "Processor when reading", "nqx", &[("", "automatic"), ("1", "1, helps most"), ("2", "2"), ("3", "3"), ("5", "5"), ("8", "8"), ("16", "16, helps least")],
        "How much the processor helps to read prompts. Pyroclast times it at the start, which is usually best. A higher number leaves more to the graphics card."),
    o("threads", "Processor threads", "nqfdxh", &[("", "automatic"), ("4", "4"), ("6", "6"), ("8", "8"), ("12", "12"), ("16", "16"), ("24", "24"), ("32", "32")],
        "How many threads calculate the experts that are not on the card. Fewer leave more of the processor to other programs. Automatic takes 16 at most."),
    o(TYPED, "Names of your proxy", "nqmfdxgh", &[("", "none")],
        "Only if a proxy on this PC, such as llama-swap, passes requests on to Pyroclast under a name of its own: write that name here, or several with commas between them. Web pages under these names may use the model too. localhost and plain addresses need no entry."),
];

/// What this PC has: no larger values are offered. `card`: GiB of graphics memory.
pub struct Limits { pub cores: usize, pub card: f64, pub ram: f64 }
impl Limits {
    fn allow(&self, option: &str, value: &str) -> bool {
        let most = match option { "threads" => self.cores as f64, "card" => self.card - 1.0, "ram" => self.ram, _ => return true };
        value.parse::<f64>().map_or(true, |v| v <= most)
    }
}

/// The options as the page wants them.
pub fn options(l: &Limits) -> String {
    let one = |x: &Opt| {
        let values: Vec<String> = x.values.iter().filter(|v| l.allow(x.name, v.0)).map(|v| format!("[{},{}]", q(v.0), q(v.1))).collect();
        format!("{{\"name\":{},\"label\":{},\"who\":{},\"typed\":{},\"values\":[{}],\"what\":{}}}", q(x.name), q(x.label), q(x.who), x.name == TYPED, values.join(","), q(&x.what.replace("{MOVER}", MOVER)))
    };
    format!("[{}]", OPTIONS.iter().map(one).collect::<Vec<_>>().join(","))
}

pub type Chosen = Vec<(String, String)>;

/// The whole file: an object, or an empty one if there is no file yet. An unreadable file is an error, so that nobody writes over it.
fn read(file: &Path) -> Result<Vec<(String, J)>, String> {
    let text = match std::fs::read_to_string(file) { Ok(t) => t, Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(vec![]), Err(e) => return Err(format!("settings.json: {e}")) };
    match J::parse(text.trim_start_matches('\u{feff}')) { Ok(J::Obj(o)) => Ok(o), _ => Err("settings.json cannot be read. Repair it or delete it: then all settings are automatic again.".into()) }
}
fn of(all: &[(String, J)], key: &str) -> Chosen {
    let Some((_, J::Obj(mine))) = all.iter().rev().find(|x| x.0 == key) else { return vec![] };
    mine.iter().filter_map(|(k, v)| Some((k.clone(), match v { J::Str(s) => s.clone(), J::Num(n) => n.clone(), _ => return None }))).collect()
}
/// What is chosen for a model. `key`: the name after --model, or the file's name for models without such a name.
pub fn load(root: &Path, key: &str) -> Chosen { read(&root.join("settings.json")).map_or(vec![], |all| of(&all, key)) }

pub fn save(root: &Path, key: &str, chosen: &Chosen) -> Result<(), String> {
    let file = root.join("settings.json");
    let mut all = read(&file)?;
    let new = J::Obj(chosen.iter().map(|(k, v)| (k.clone(), J::Str(v.clone()))).collect());
    if chosen.is_empty() { all.retain(|x| x.0 != key); } else if let Some(x) = all.iter_mut().find(|x| x.0 == key) { x.1 = new; } else { all.push((key.into(), new)); }
    replace(&file, &pretty(&J::Obj(all), 0))
}
/// Whether the model may be used from the network, and where. Not among the options on the settings page: the switch on the Setup page explains it.
pub const LAN: [&str; 3] = ["lan", "lan-bind", "lan-port"];
pub fn set_lan(root: &Path, key: &str, on: bool, way: crate::server::Way) -> Result<(), String> {
    let mut chosen = load(root, key);
    chosen.retain(|c| !LAN.contains(&c.0.as_str()));
    if on { chosen.push(("lan".into(), "on".into())); }
    if !way.ip.is_unspecified() { chosen.push(("lan-bind".into(), way.ip.to_string())); }
    if let Some(p) = way.port { chosen.push(("lan-port".into(), p.to_string())); }
    save(root, key, &chosen)
}
/// Writes a file in one go: whoever reads it meanwhile sees the old or the new one.
pub fn replace(file: &Path, text: &str) -> Result<(), String> {
    let new = file.with_extension("json.new");
    std::fs::write(&new, text).and_then(|_| std::fs::rename(&new, file)).map_err(|e| format!("{}: {e}", file.display()))
}
/// The same for what other users of this PC must not read. On Windows the user's folders are closed to them anyway.
pub fn replace_private(file: &Path, text: &str) -> Result<(), String> {
    #[cfg(unix)] {
        use std::os::unix::fs::OpenOptionsExt;
        let new = file.with_extension("json.new");
        let _ = std::fs::remove_file(&new); // one that is there would keep its own rights
        std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(&new).map_err(|e| format!("{}: {e}", new.display()))?;
    }
    replace(file, text)
}
/// Two spaces for each level.
fn pretty(j: &J, deep: usize) -> String {
    match j {
        J::Obj(o) if !o.is_empty() => {
            let pad = "  ".repeat(deep + 1);
            format!("{{\n{}\n{}}}", o.iter().map(|(k, v)| format!("{pad}{}: {}", q(k), pretty(v, deep + 1))).collect::<Vec<_>>().join(",\n"), "  ".repeat(deep))
        }
        x => x.python(),
    }
}

fn plain(k: &str, v: &str) -> bool {
    let word = |v: &str, also: &str| !v.is_empty() && v.chars().all(|c| c.is_ascii_alphanumeric() || also.contains(c));
    let name = |v: &str| word(v, "_.-") && !v.starts_with(['-', '.']);
    match k { TYPED => v.split(',').all(name), FILE => name(v), _ => word(v, "_.") }
}
/// Whether a file can be named in settings.json; the start scripts let no blanks through.
pub fn is_file_name(n: &str) -> bool { plain(FILE, n) }
/// Names as people write them, also copied from the address bar, as `--hosts` wants them.
fn names(v: &str) -> Result<String, String> {
    let all: Vec<String> = v.split(|c: char| c == ',' || c.is_whitespace()).filter(|n| !n.is_empty()).map(|n| crate::server::bare(n).split('/').next().unwrap_or("").to_string()).collect();
    match all.iter().find(|n| !plain(TYPED, n)) { Some(n) => Err(format!("'{n}' is not a name. Write it like ai.example.com")), None => Ok(all.join(",")) }
}
/// As options for the start. Only known names and plain values get through, as in pyroclast.ps1.
pub fn args(chosen: &Chosen) -> Vec<String> {
    // these say nothing without the other
    let alone = |k: &str| [("kv-window", "kv-spill"), ("lora-scale", FILE)].iter().any(|x| x.0 == k && !chosen.iter().any(|c| c.0 == x.1 && plain(x.1, &c.1)));
    chosen.iter().filter(|(k, v)| (LAN.contains(&k.as_str()) || OPTIONS.iter().any(|o| o.name == k)) && plain(k, v) && !alone(k)).flat_map(|(k, v)| [format!("--{k}"), v.clone()]).collect()
}

/// Settings from the page: only options for this model, with values that are offered or that were there before.
pub fn check(from: &J, who: char, old: &Chosen, l: &Limits) -> Result<Chosen, String> {
    let J::Obj(from) = from else { return Err("no settings".into()) };
    let mut new = vec![];
    for (k, v) in from {
        let v = v.str().ok_or("a setting is not a text")?;
        let o = OPTIONS.iter().find(|o| o.name == k && o.who.contains(who)).ok_or_else(|| format!("this model has no setting '{k}'"))?;
        let typed = if k == TYPED { names(v)? } else { v.to_string() };
        if typed.is_empty() { continue; }
        if k == TYPED { new.push((k.clone(), typed)); continue; }
        let kept = plain(k, v) && (k == FILE || old.iter().any(|x| x.0 == *k && x.1 == v));
        if !kept && !o.values.iter().any(|x| x.0 == v && l.allow(k, v)) { return Err(format!("{}: '{v}' is not one of the choices", o.label)); }
        new.push((k.clone(), v.to_string()));
    }
    // what this list does not know stays as it is
    new.extend(old.iter().filter(|x| !OPTIONS.iter().any(|o| o.name == x.0)).cloned());
    Ok(new)
}

#[cfg(test)]
mod tests {
    use super::*;
    const PC: Limits = Limits { cores: 8, card: 16.0, ram: 32.0 };
    fn folder(tag: &str) -> std::path::PathBuf { let d = std::env::temp_dir().join(format!("pyroclast-ui-{}-{tag}", std::process::id())); let _ = std::fs::remove_dir_all(&d); std::fs::create_dir_all(&d).unwrap(); d }

    #[test] fn the_start_scripts_pass_them_on() {
        let (windows, linux) = (include_str!("../../pyroclast.ps1"), include_str!("../../tools/start.py"));
        for o in OPTIONS.iter().map(|o| o.name).chain(LAN) { assert!(windows.contains(&format!("'{o}'")) && linux.contains(&format!("\"{o}\"")), "{o}"); }
    }
    #[test] fn only_known_and_plain_options_start() {
        let c = |x: &[(&str, &str)]| -> Chosen { x.iter().map(|x| (x.0.into(), x.1.into())).collect() };
        assert_eq!(args(&c(&[("ctx", "65536"), ("bind", "0.0.0.0"), ("kv", "int8 --bind 0.0.0.0"), ("kv-window", "4")])), ["--ctx", "65536"]);
        assert_eq!(args(&c(&[("kv-window", "4"), ("kv-spill", "2")])), ["--kv-window", "4", "--kv-spill", "2"]);
        assert_eq!(args(&c(&[("lora-scale", "0.5"), ("lora", "Muse-x_F16.gguf")])), ["--lora-scale", "0.5", "--lora", "Muse-x_F16.gguf"]);
        for bad in ["a b.gguf", "..\\x.gguf", "-x", "a,b", "a/b.gguf"] { assert!(args(&c(&[("lora-scale", "0.5"), ("lora", bad)])).is_empty(), "{bad}"); }
    }
    #[test] fn names_are_typed() {
        let ask = |s: &str| check(&J::Obj(vec![(TYPED.into(), J::Str(s.into()))]), 'q', &vec![], &PC);
        for (typed, saved) in [("ai.example.com", "ai.example.com"), (" https://AI.example.com:8443/v1 , my_box,llama-swap ", "ai.example.com,my_box,llama-swap"), ("a b", "a,b")] {
            let new = ask(typed).unwrap();
            assert_eq!(new, [(TYPED.to_string(), saved.to_string())]);
            assert_eq!(args(&new), ["--hosts", saved]);
        }
        assert!(ask(" , ").unwrap().is_empty());
        for bad in ["*.example.com", "--bind", "a,-b", "[::1]", "a\"b", "a;b", "http://", "ä.example"] { assert!(ask(bad).is_err(), "{bad}"); }
        // by hand in settings.json
        for bad in ["a --bind 0.0.0.0", "a,--bind", "a,,b", "a, b", ""] { assert!(args(&vec![(TYPED.into(), bad.into())]).is_empty(), "{bad}"); }
        assert!(args(&vec![("ctx".into(), "1-2".into())]).is_empty());
    }
    #[test] fn lan_is_kept_for_one_model() {
        let d = folder("lan");
        let (all, one) = (crate::server::Way::default(), crate::server::Way::new("192.168.1.5", Some(8099.0), 8083).unwrap());
        save(&d, "a", &vec![("ctx".into(), "65536".into())]).unwrap();
        set_lan(&d, "a", true, all).unwrap();
        set_lan(&d, "a", true, all).unwrap();
        assert_eq!((args(&load(&d, "a")), args(&load(&d, "b"))), (["--ctx", "65536", "--lan", "on"].map(String::from).to_vec(), vec![]));
        set_lan(&d, "a", true, one).unwrap();
        assert_eq!(args(&load(&d, "a")), ["--ctx", "65536", "--lan", "on", "--lan-bind", "192.168.1.5", "--lan-port", "8099"]);
        // switched off, the address is still there for the next time
        set_lan(&d, "a", false, one).unwrap();
        assert_eq!(args(&load(&d, "a")), ["--ctx", "65536", "--lan-bind", "192.168.1.5", "--lan-port", "8099"]);
        set_lan(&d, "a", false, all).unwrap();
        assert_eq!(load(&d, "a"), [("ctx".into(), "65536".into())]);
        let _ = std::fs::remove_dir_all(&d);
    }
    #[test] fn checks_what_the_page_sends() {
        let old = vec![("ctx".to_string(), "70000".to_string()), ("later".to_string(), "1".to_string())];
        let ask = |s: &str, who| check(&J::parse(s).unwrap(), who, &old, &PC);
        assert_eq!(ask(r#"{"ctx":"70000","reserve":"","guess":"0"}"#, 'q').unwrap(), [("ctx".to_string(), "70000".to_string()), ("guess".into(), "0".into()), ("later".into(), "1".into())]);
        for bad in [r#"{"bind":"0.0.0.0"}"#, r#"{"ctx":"70001"}"#, r#"{"threads":"16"}"#, r#"{"card":"16"}"#, r#"{"ram":"64"}"#, r#"{"ctx":5}"#, r#"[1]"#] { assert!(ask(bad, 'q').is_err(), "{bad}"); }
        assert!(ask(r#"{"swaps":"4"}"#, 'm').is_err()); // not for Muse
        assert!(ask(r#"{"lora":"a-b.gguf","lora-scale":"0.5"}"#, 'm').is_ok() && ask(r#"{"lora":"../b.gguf"}"#, 'm').is_err() && ask(r#"{"lora":"b.gguf"}"#, 'q').is_err());
        assert!(ask(r#"{"slots":"2"}"#, 'm').is_ok() && ask(r#"{"slots":"8"}"#, 'x').is_ok() && ask(r#"{"slots":"4","turns":"even"}"#, 'g').is_ok());
        assert!(ask(r#"{"guess":"7","kv":"k6v4","picture-tokens":"560"}"#, 'g').is_ok() && ask(r#"{"guess":"7"}"#, 'x').is_err() && ask(r#"{"slots":"8"}"#, 'g').is_err());
        assert!(!options(&PC).contains("[\"64\",\"64 GiB\"]") && options(&PC).contains("[\"32\",\"32 GiB\"]"));
    }
    #[test] fn keeps_the_other_models() {
        let d = folder("settings");
        std::fs::write(d.join("settings.json"), "\u{feff}{\"qwen4\": {\"ctx\": \"65536\"}, \"muse\": {\"reserve\": 3}}").unwrap();
        assert_eq!(load(&d, "muse"), [("reserve".to_string(), "3".to_string())]);
        save(&d, "nemochonk", &vec![("slots".into(), "4".into())]).unwrap();
        save(&d, "muse", &vec![]).unwrap();
        assert_eq!(std::fs::read_to_string(d.join("settings.json")).unwrap(), "{\n  \"qwen4\": {\n    \"ctx\": \"65536\"\n  },\n  \"nemochonk\": {\n    \"slots\": \"4\"\n  }\n}");
        std::fs::write(d.join("settings.json"), "{ broken").unwrap();
        assert!(save(&d, "muse", &vec![]).is_err() && load(&d, "muse").is_empty());
        assert_eq!(std::fs::read_to_string(d.join("settings.json")).unwrap(), "{ broken");
        let _ = std::fs::remove_dir_all(&d);
    }
}
