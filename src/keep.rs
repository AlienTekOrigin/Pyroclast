// Chats on the SSD. What an engine knows of a chat (its context, bit for bit, and a few checkpoints) goes into a file, so that nobody has to
// read the chat again after a restart. Two ways lead here:
//   --keep-chats GIB       long chats are saved by themselves while nothing else is to do, and come back when a request goes on with one
//   --slot-save-path DIR   POST /slots/0?action=save or restore with {"filename":"chat1.bin"}, as in llama.cpp and Strata
//
// A file: MAGIC, the length of the head (4 bytes), the head (lines of text), the tokens (4 bytes each), the engine's bytes, and a sum of all
// that follows the head's length. The head says which model, version and settings the bytes belong to; with others they mean nothing, so
// such a file is not used. The tokens are the chat's text for anyone who has the model: whoever can read the file can read the chat.
use crate::json::q;
use crate::run::{Engine, Head, Part};
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::Sender;
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime};

const MAGIC: &[u8; 16] = b"PYROCLAST CHAT 1";
/// Shorter chats are read again as fast as they would come back.
const LEAST: usize = 8192;
/// Nothing is saved before the PC has been left alone for so long, unless `--keep-idle` says otherwise.
pub const IDLE: Duration = Duration::from_secs(10);
/// So much of the drive stays free.
const SPARE: u64 = 4 << 30;
/// Where the chats go that are saved by themselves, in the folder that Pyroclast was started in.
pub const FOLDER: &str = "saved-chats";

/// The files that the model in use was loaded from.
pub static FILES: Mutex<Vec<PathBuf>> = Mutex::new(vec![]);

/// Finds damaged files; it is no protection against forged ones. How the bytes are cut into pieces does not matter.
struct Sum { a: [u64; 4], rest: [u8; 32], have: usize, n: u64 }
impl Sum {
    fn new() -> Sum { Sum { a: [0x9E37_79B9_7F4A_7C15, 0xC2B2_AE3D_27D4_EB4F, 0x1656_67B1_9E37_79F9, 0x27D4_EB2F_1656_67C5], rest: [0; 32], have: 0, n: 0 } }
    fn block(a: &mut [u64; 4], b: &[u8]) { for (x, w) in a.iter_mut().zip(b.chunks_exact(8)) { *x = (*x ^ u64::from_le_bytes(w.try_into().unwrap())).wrapping_mul(0x9FB2_1C65_1E98_DF25).rotate_left(29); } }
    fn add(&mut self, mut b: &[u8]) {
        self.n += b.len() as u64;
        if self.have > 0 {
            let k = b.len().min(32 - self.have);
            self.rest[self.have..self.have + k].copy_from_slice(&b[..k]);
            self.have += k;
            b = &b[k..];
            if self.have < 32 { return; }
            Self::block(&mut self.a, &self.rest);
            self.have = 0;
        }
        let whole = b.chunks_exact(32);
        let left = whole.remainder();
        for c in whole { Self::block(&mut self.a, c); }
        self.rest[..left.len()].copy_from_slice(left);
        self.have = left.len();
    }
    fn end(mut self) -> u64 {
        self.rest[self.have..].fill(0);
        Self::block(&mut self.a, &self.rest);
        self.a.iter().fold(self.n, |s, x| (s ^ x ^ (x >> 31)).wrapping_mul(0x9FB2_1C65_1E98_DF25).rotate_left(29))
    }
}

/// Which model these files are: their sizes, beginnings and ends.
pub fn model_of(files: &[PathBuf]) -> Result<String, String> {
    use std::io::{Seek, SeekFrom};
    let mut s = Sum::new();
    let mut b = vec![0u8; 1 << 20];
    for p in files {
        let mut read = || -> std::io::Result<()> {
            let mut f = File::open(p)?;
            let n = f.metadata()?.len();
            s.add(&n.to_le_bytes());
            let k = n.min(b.len() as u64) as usize;
            f.read_exact(&mut b[..k])?;
            s.add(&b[..k]);
            f.seek(SeekFrom::Start(n - k as u64))?;
            f.read_exact(&mut b[..k])?;
            s.add(&b[..k]);
            Ok(())
        };
        read().map_err(|e| format!("{}: {e}", p.display()))?;
    }
    Ok(format!("{:016x}", s.end()))
}

fn bytes_of(t: &[u32]) -> Vec<u8> { t.iter().flat_map(|x| x.to_le_bytes()).collect() }
fn head_text(who: &str, h: &Head) -> String {
    let marks: Vec<String> = h.marks.iter().map(|m| format!("{}:{}:{}", m.0, m.1 as u8, m.2)).collect();
    format!("who {who}\ntokens {}\nmarks {}\nbytes {}\n", h.tokens.len(), marks.join(","), h.bytes)
}
/// The text again as (who, number of tokens, head without its tokens).
fn parse_head(t: &str) -> Option<(String, usize, Head)> {
    let of = |k: &str| t.lines().find_map(|l| l.strip_prefix(k)?.strip_prefix(' '));
    let marks = of("marks")?.split(',').filter(|m| !m.is_empty()).map(|m| {
        let w: Vec<&str> = m.split(':').collect();
        let [p, b, s] = w[..] else { return None };
        Some((p.parse().ok()?, b == "1", s.parse().ok()?))
    }).collect::<Option<Vec<_>>>()?;
    Some((of("who")?.into(), of("tokens")?.parse().ok()?, Head { tokens: vec![], marks, bytes: of("bytes")?.parse().ok()? }))
}

/// A file up to where the engine's bytes begin.
struct Open { f: File, who: String, head: Head, sum: Sum, all: u64 }
fn open(p: &Path) -> Result<Open, String> {
    let bad = || "this is no saved chat, or it is damaged".to_string();
    let mut f = File::open(p).map_err(|e| e.to_string())?;
    let all = f.metadata().map_err(|e| e.to_string())?.len();
    let mut start = [0u8; 20];
    f.read_exact(&mut start).map_err(|_| bad())?;
    let n = u32::from_le_bytes(start[16..].try_into().unwrap()) as usize;
    if &start[..16] != MAGIC || n > 1 << 20 { return Err(bad()); }
    let mut text = vec![0u8; n];
    f.read_exact(&mut text).map_err(|_| bad())?;
    let (who, tokens, mut head) = std::str::from_utf8(&text).ok().and_then(parse_head).ok_or_else(bad)?;
    // nothing is believed that the file's length does not bear out
    let want = (tokens as u64).checked_mul(4).and_then(|t| t.checked_add(head.bytes as u64)).and_then(|x| x.checked_add(20 + n as u64 + 8));
    if want != Some(all) { return Err(bad()); }
    let mut t = vec![0u8; tokens * 4];
    f.read_exact(&mut t).map_err(|_| bad())?;
    let mut sum = Sum::new();
    sum.add(&text);
    sum.add(&t);
    head.tokens = t.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    Ok(Open { f, who, head, sum, all })
}

/// A chat that was saved by itself. `ours`: with this model and these settings.
struct Entry { file: PathBuf, ours: bool, head: Head, all: u64, used: SystemTime }

/// `most`: bytes for the chats that are saved by themselves, 0: none. `asked`: where the files are that a request names.
/// `idle`: how long the engine must be left alone before it saves a chat.
pub struct Keeper { who: String, dir: PathBuf, most: u64, asked: Option<PathBuf>, idle: Duration, list: Vec<Entry>, /// chats that cannot be saved, and whether none can
    skip: Vec<u64>, full: bool }

/// A request to save or restore the chat of a slot; the answer is JSON, or an HTTP code and what is wrong. `id`: by which it can be taken back.
pub struct Ask { pub id: u64, pub slot: usize, pub save: bool, pub name: String, pub to: Sender<Answer> }
pub type Answer = Result<String, (u16, String)>;

/// Only a name, and none with a meaning of its own on some system.
pub fn plain(name: &str) -> bool {
    let stem = name.split('.').next().unwrap_or("").to_ascii_uppercase();
    let device = matches!(&stem[..], "CON" | "PRN" | "AUX" | "NUL") || stem.len() == 4 && (stem.starts_with("COM") || stem.starts_with("LPT"));
    !name.is_empty() && name.len() <= 128 && !device && !name.starts_with(['.', ' ']) && !name.ends_with(['.', ' ']) && name.bytes().all(|c| c.is_ascii_alphanumeric() || b"._- ".contains(&c))
}
fn common(a: &[u32], b: &[u32]) -> usize { a.iter().zip(b).take_while(|(a, b)| a == b).count() }
fn gib(n: u64) -> f64 { n as f64 / (1u64 << 30) as f64 }

/// Which of the chats `known` is worth a file: it is long, and much of it is in none of the files yet.
fn worth(known: &[&[u32]], saved: &[&[u32]]) -> Option<usize> {
    (0..known.len()).find(|&i| {
        let t = known[i];
        let had = saved.iter().map(|s| common(s, t)).max().unwrap_or(0);
        t.len() >= LEAST && t.len() - had >= (t.len() / 8).max(4096)
    })
}
/// Whether a new file with the chat `new` makes one with `old` needless: it holds as good as all of it.
fn covers(new: &[u32], old: &[u32]) -> bool { common(new, old) >= old.len() / 10 * 9 }

impl Keeper {
    /// `keep`: --keep-chats. `asked`: --slot-save-path. `idle`: --keep-idle. None if neither is wanted.
    pub fn open(e: &mut dyn Engine, keep: f64, asked: Option<PathBuf>, idle: Duration) -> Result<Option<Keeper>, String> {
        if keep <= 0.0 && asked.is_none() { return Ok(None); }
        if e.opt().park == 0 { return Err("--keep-chats and --slot-save-path need RAM for chats that come back: --park must not be 0".into()); }
        if let Some(d) = &asked { std::fs::create_dir_all(d).map_err(|x| format!("--slot-save-path {}: {x}", d.display()))?; }
        let who = format!("{} {} {}", crate::VERSION, model_of(&FILES.lock().unwrap())?, e.shape());
        let mut k = Keeper { who, dir: crate::ui::data().unwrap_or_default().join(FOLDER), most: (keep.max(0.0) * (1u64 << 30) as f64) as u64, asked, idle, list: vec![], skip: vec![], full: false };
        if k.most > 0 {
            std::fs::create_dir_all(&k.dir).map_err(|x| format!("{FOLDER}: {x}"))?;
            k.look();
            k.make_room();
            let (n, all) = k.list.iter().filter(|x| x.ours).fold((0, 0), |s, x| (s.0 + 1, s.1 + x.all));
            crate::logging::info_err(format!("long chats are kept on the SSD, in {}, up to {:.0} GiB: {n} of this model there now, {:.1} GiB", k.dir.display(), gib(k.most), gib(all)));
        }
        Ok(Some(k))
    }
    /// How long the engine must be left alone before a chat is saved.
    pub fn idle_after(&self) -> Duration { self.idle }
    fn look(&mut self) {
        for f in std::fs::read_dir(&self.dir).into_iter().flatten().flatten() {
            let (file, name) = (f.path(), f.file_name().to_string_lossy().into_owned());
            if !name.starts_with("auto-") { continue; }
            if name.ends_with(".new") { let _ = std::fs::remove_file(&file); continue; } // the program ended while it was written
            if !name.ends_with(".chat") { continue; }
            match open(&file) {
                Ok(o) => { let used = f.metadata().and_then(|m| m.modified()).unwrap_or(SystemTime::UNIX_EPOCH); self.list.push(Entry { file, ours: o.who == self.who, head: o.head, all: o.all, used }) }
                Err(_) => { let _ = std::fs::remove_file(&file); }
            }
        }
    }
    fn drop_entry(&mut self, i: usize) { let x = self.list.remove(i); let _ = std::fs::remove_file(x.file); }
    /// The chats that were used longest ago go, whichever model they are of, until the others fit.
    fn make_room(&mut self) {
        while self.list.iter().map(|x| x.all).sum::<u64>() > self.most {
            let i = (0..self.list.len()).min_by_key(|&i| self.list[i].used).unwrap();
            self.drop_entry(i);
        }
    }

    /// The chats on the SSD that this model can go on with.
    pub fn saved(&self) -> impl Iterator<Item = &[u32]> { self.list.iter().filter(|x| x.ours).map(|x| &x.head.tokens[..]) }
    /// Before the engine looks for what it knows of a request: if a file knows more, that chat comes back.
    pub fn before(&mut self, e: &mut dyn Engine, ids: &[u32]) {
        if self.list.is_empty() || ids.len() < LEAST { return; }
        let Some((keep, i)) = self.list.iter().enumerate().filter(|x| x.1.ours).map(|(i, x)| (x.head.keeps(ids), i)).max() else { return };
        if keep < LEAST / 2 || keep <= e.knows(ids) + 2048 { return; }
        let t = Instant::now();
        match self.load(e, &self.list[i].file) {
            Ok((n, all)) => {
                let x = &mut self.list[i];
                x.used = SystemTime::now();
                let _ = File::options().write(true).open(&x.file).and_then(|f| f.set_modified(x.used));
                crate::logging::info(format!("a chat of {n} tokens is back from the SSD: {:.1} GiB in {:.1} s", gib(all), t.elapsed().as_secs_f64()));
            }
            Err((damaged, why)) => {
                crate::logging::request_warn(format!("a chat on the SSD could not be used: {why}"));
                if damaged { self.drop_entry(i); } else { self.list[i].ours = false; }
            }
        }
    }
    /// Tokens and bytes, or whether the file is to blame, and what is wrong.
    fn load(&self, e: &mut dyn Engine, file: &Path) -> Result<(usize, u64), (bool, String)> {
        let Open { mut f, who, head, sum, all } = open(file).map_err(|x| (true, x))?;
        if who != self.who { return Err((false, "it was saved with another model, version or settings".into())); }
        let (n, mut left, mut sum, mut damaged) = (head.tokens.len(), head.bytes, Some(sum), false);
        let r = e.take_in(head, &mut |b| {
            for c in b.chunks_mut(8 << 20) { if let Err(x) = f.read_exact(c) { damaged = true; return Err(x.to_string()); } sum.as_mut().unwrap().add(c); }
            left -= b.len();
            if left > 0 { return Ok(()); }
            // the last piece: the engine takes the chat only if all of it is right
            let mut s = [0u8; 8];
            if f.read_exact(&mut s).is_err() || u64::from_le_bytes(s) != sum.take().unwrap().end() { damaged = true; return Err("the file is damaged".into()); }
            Ok(())
        });
        r.map(|_| (n, all)).map_err(|x| (damaged, x))
    }

    /// Writes chat `i` of `known`. None: stopped, because something else is to do. An error says whether other chats would fail as well.
    fn write(&self, e: &mut dyn Engine, i: usize, file: &Path, most: u64, stop: &mut dyn FnMut() -> bool) -> Result<Option<(Head, u64)>, (bool, String)> {
        let new = PathBuf::from(format!("{}.new", file.display()));
        let mut f = File::create(&new).map_err(|x| (true, x.to_string()))?;
        let (mut sum, mut head, mut all, mut bad) = (Sum::new(), None, 0u64, None::<(bool, String)>);
        let r = e.hand_out(i, &mut |p| {
            if stop() { return false; }
            let r = match p {
                Part::Head(h) => {
                    let (text, tokens) = (head_text(&self.who, h), bytes_of(&h.tokens));
                    all = (20 + text.len() + tokens.len() + h.bytes + 8) as u64;
                    if all > most { bad = Some((false, format!("it takes {:.1} GiB, more than all chats may", gib(all)))); return false; }
                    if crate::ui::room(file.parent().unwrap_or(Path::new("."))).is_some_and(|r| r.0 < all + SPARE) { bad = Some((true, "the drive is nearly full".into())); return false; }
                    sum.add(text.as_bytes());
                    sum.add(&tokens);
                    head = Some(h.clone());
                    f.write_all(MAGIC).and_then(|_| f.write_all(&(text.len() as u32).to_le_bytes())).and_then(|_| f.write_all(text.as_bytes())).and_then(|_| f.write_all(&tokens))
                }
                Part::Bytes(b) => { sum.add(b); f.write_all(b) }
            };
            if let Err(x) = r { bad = Some((true, x.to_string())); return false; }
            true
        });
        let r = match (r, bad) { (_, Some(x)) => Err(x), (Err(x), _) => Err((false, x)), (Ok(go), None) => Ok(go) };
        let r = r.and_then(|go| if !go { Ok(false) } else { f.write_all(&sum.end().to_le_bytes()).map_err(|x| (true, x.to_string())).map(|_| true) });
        drop(f);
        let r = r.and_then(|go| if go { std::fs::rename(&new, file).map_err(|x| (true, x.to_string())).map(|_| true) } else { Ok(false) });
        if !matches!(r, Ok(true)) { let _ = std::fs::remove_file(&new); }
        r.map(|go| if go { head.map(|h| (h, all)) } else { None })
    }
    /// Nothing is to do at the moment: saves one chat, if one is worth it. Whether it is worth asking again soon.
    pub fn idle(&mut self, e: &mut dyn Engine, stop: &mut dyn FnMut() -> bool) -> bool {
        if self.most == 0 || self.full { return false; }
        let ours: Vec<&[u32]> = self.list.iter().filter(|x| x.ours).map(|x| &x.head.tokens[..]).collect();
        let name = |t: &[u32]| { let mut s = Sum::new(); s.add(self.who.as_bytes()); s.add(&bytes_of(t)); s.end() };
        let mut known = e.known();
        if !self.skip.is_empty() { for t in &mut known { if t.len() >= LEAST && self.skip.contains(&name(t)) { *t = &[]; } } }
        let Some(i) = worth(&known, &ours) else { return false };
        let id = name(known[i]);
        let file = self.dir.join(format!("auto-{id:016x}.chat"));
        let t = Instant::now();
        match self.write(e, i, &file, self.most, stop) {
            Ok(None) => true,
            Ok(Some((head, all))) => {
                crate::logging::info(format!("a chat of {} tokens is on the SSD now: {:.1} GiB in {:.1} s", head.tokens.len(), gib(all), t.elapsed().as_secs_f64()));
                while let Some(i) = self.list.iter().position(|x| x.file == file || x.ours && covers(&head.tokens, &x.head.tokens)) { let x = self.list.remove(i); if x.file != file { let _ = std::fs::remove_file(x.file); } }
                self.list.push(Entry { file, ours: true, head, all, used: SystemTime::now() });
                self.make_room();
                true
            }
            Err((true, x)) => { crate::logging::request_warn(format!("chats are not saved to the SSD any more until the next start: {x}")); self.full = true; false }
            Err((false, x)) => { crate::logging::request_warn(format!("a chat could not be saved to the SSD: {x}")); self.skip.push(id); true }
        }
    }

    /// What a request asks for, with names and numbers as in llama.cpp.
    pub fn answer(&self, e: &mut dyn Engine, a: &Ask) -> Answer {
        let Some(dir) = &self.asked else { return Err((501, "start Pyroclast with --slot-save-path DIR for this".into())) };
        if !plain(&a.name) { return Err((400, "'filename' must be a plain file name, without a folder".into())); }
        if a.slot >= e.slots() { return Err((400, format!("there is no slot {}: this start has {}", a.slot, e.slots()))); }
        let (file, t) = (dir.join(&a.name), Instant::now());
        let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
        if a.save {
            if e.known()[a.slot].is_empty() { return Err((400, "there is no chat in this slot".into())); }
            // someone else's file stays
            if file.exists() && open(&file).is_err() { return Err((400, format!("{} exists and is no saved chat", a.name))); }
            match self.write(e, a.slot, &file, u64::MAX, &mut || false) {
                Ok(Some((h, all))) => Ok(format!("{{\"id_slot\":{},\"filename\":{},\"n_saved\":{},\"n_written\":{all},\"timings\":{{\"save_ms\":{:.1}}}}}", a.slot, q(&a.name), h.tokens.len(), ms(t))),
                Ok(None) => Err((500, "stopped".into())),
                Err((_, x)) => Err((if x.contains("full") { 507 } else { 500 }, x)),
            }
        } else {
            if !file.is_file() { return Err((404, format!("there is no {}", a.name))); }
            match self.load(e, &file) {
                Ok((n, all)) => Ok(format!("{{\"id_slot\":{},\"filename\":{},\"n_restored\":{n},\"n_read\":{all},\"timings\":{{\"restore_ms\":{:.1}}}}}", a.slot, q(&a.name), ms(t))),
                Err((_, x)) => Err((400, x)),
            }
        }
    }
}

/// Hands out the present chat, which has to be long, takes it in again and hands it out once more: is every bit the same? And does the model
/// write the same text from there as without all that? Meanwhile no expert may move, because the card and the processor round differently.
pub fn there_and_back(e: &mut dyn Engine) -> Result<String, String> {
    fn whole(e: &mut dyn Engine) -> Result<(Head, Vec<u8>), String> {
        let (mut head, mut b) = (Head::default(), vec![]);
        if !e.hand_out(0, &mut |p| { match p { Part::Head(h) => head = h.clone(), Part::Bytes(x) => b.extend_from_slice(x) } true })? { return Err("it stopped".into()); }
        if b.len() != head.bytes { return Err(format!("{} bytes instead of {}", b.len(), head.bytes)); }
        Ok((head, b))
    }
    const N: usize = 100;
    fn text(e: &mut dyn Engine, first: u32) -> Vec<u32> {
        let mut out = vec![];
        let sp = crate::run::Sampling { temp: 0.0, top_p: 1.0, min_p: 0.0, top_k: 0, seed: 1, penalty: Default::default() };
        if e.slots() == 1 { e.generate(first, N, &sp, None, &mut |x| { out.push(x); true }); }
        out
    }
    let swaps = std::mem::replace(&mut e.opt().swaps, 0);
    // the first text fills the room on the card that reading has left; from then on the experts stay where they are
    let first = e.tokens()[10];
    let first = text(e, first).last().copied().unwrap_or(first);
    let (h, a) = whole(e)?;
    let want = text(e, first);
    e.reset();
    let mut at = 0;
    e.take_in(h.clone(), &mut |to| { to.copy_from_slice(&a[at..at + to.len()]); at += to.len(); Ok(()) })?;
    let next: Vec<u32> = h.tokens.iter().copied().chain([first]).collect();
    if !e.switch_to(&next) { return Err("it did not come back".into()); }
    let (g, b) = whole(e)?;
    if g != h { return Err(format!("its checkpoints were {:?} and are {:?}", h.marks, g.marks)); }
    let bad = a.iter().zip(&b).filter(|(a, b)| a != b).count();
    if bad > 0 { return Err(format!("{bad} of {} bytes differ, the first at {}", a.len(), a.iter().zip(&b).position(|(a, b)| a != b).unwrap())); }
    let got = text(e, first);
    e.opt().swaps = swaps;
    let same = got.iter().zip(&want).take_while(|(a, b)| a == b).count();
    if same < want.len() || got.len() != want.len() { return Err(format!("every bit is the same, but only {same} of {} words written from there", want.len())); }
    Ok(format!("{} tokens with {} checkpoints, {:.1} MiB: every bit is the same{}", h.tokens.len(), h.marks.len(), a.len() as f64 / 1048576.0, if want.is_empty() { String::new() } else { format!(", and so are the {} tokens written from there", want.len()) }))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn a_sum_does_not_depend_on_the_pieces() {
        let b: Vec<u8> = (0..1000u32).map(|i| (i * 7919 >> 3) as u8).collect();
        let of = |cut: &[usize]| { let (mut s, mut at) = (Sum::new(), 0); for &n in cut { s.add(&b[at..at + n]); at += n; } s.add(&b[at..]); s.end() };
        let one = of(&[]);
        for cut in [&[1][..], &[31, 1, 32], &[0, 5, 27, 100], &[999]] { assert_eq!(of(cut), one); }
        let mut c = b.clone();
        for i in [0, 500, 999] { c[i] ^= 1; let mut s = Sum::new(); s.add(&c); assert_ne!(s.end(), one); c[i] ^= 1; }
        let mut s = Sum::new();
        s.add(&b);
        s.add(&[0]);
        assert_ne!(s.end(), one); // a longer file, even if only by zeros
    }
    #[test] fn heads_are_read_as_written() {
        let h = Head { tokens: vec![], marks: vec![(1024, true, 0), (9000, false, 77)], bytes: 123_456_789_012 };
        assert_eq!(parse_head(&head_text("0.6.25 ab kv f16", &h)), Some(("0.6.25 ab kv f16".into(), 0, h)));
        let none = Head { tokens: vec![], marks: vec![], bytes: 1 };
        assert_eq!(parse_head(&head_text("x", &none)), Some(("x".into(), 0, none)));
        for bad in ["", "who x\ntokens 1\nmarks 5\nbytes 3\n", "who x\ntokens -1\nmarks \nbytes 3\n", "who x\ntokens 1\nmarks \n"] { assert_eq!(parse_head(bad), None, "{bad}"); }
    }
    #[test] fn files_that_are_no_chats() {
        let d = std::env::temp_dir().join(format!("pyroclast-keep-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let f = d.join("x.chat");
        let whole = |tokens: usize| { let text = format!("who x\ntokens {tokens}\nmarks \nbytes 4\n"); [&MAGIC[..], &(text.len() as u32).to_le_bytes(), text.as_bytes(), &[1, 0, 0, 0, 2, 0, 0, 0], &[9; 4], &[0; 8]].concat() };
        std::fs::write(&f, whole(2)).unwrap();
        let o = open(&f).unwrap();
        assert_eq!((o.head.tokens, o.head.bytes, &o.who[..]), (vec![1, 2], 4, "x"));
        let mut cut = whole(2);
        cut.pop();
        for bad in [vec![], b"PYROCLAST CHAT 1".to_vec(), vec![7; 100], cut, whole(3), whole(usize::MAX / 2), [&MAGIC[..], &[255; 4]].concat()] { std::fs::write(&f, bad).unwrap(); assert!(open(&f).is_err()); }
        let _ = std::fs::remove_dir_all(&d);
    }
    #[test] fn only_plain_names() {
        for good in ["chat1.bin", "a", "My chat-2_b.v1.bin", "console.bin"] { assert!(plain(good), "{good}"); }
        for bad in ["", ".", "..", "../x", "a/b", "a\\b", "c:x", "C:\\x", ".hidden", "x.", "x ", "nul", "CON.bin", "com1.bin", "a\nb", "caf\u{e9}", "a*"] { assert!(!plain(bad), "{bad}"); }
        assert!(!plain(&"a".repeat(129)));
    }
    #[test] fn saves_what_is_long_and_new() {
        let chat = |n: usize, k: u32| -> Vec<u32> { (0..n as u32).map(|i| if i < 2000 { i } else { i * 10 + k }).collect() };
        let (a, b, short) = (chat(20_000, 1), chat(30_000, 2), chat(8000, 3));
        assert_eq!(worth(&[&short, &a], &[]), Some(1));
        assert_eq!(worth(&[&a, &b], &[&a]), Some(1));
        assert_eq!(worth(&[&a, &b, &[]], &[&a, &b]), None);
        assert_eq!(worth(&[&a], &[&a[..17_000]]), None); // a little more is read again just as fast
        assert_eq!(worth(&[&a], &[&a[..15_000]]), Some(0));
        assert!(covers(&a, &a[..15_000]) && !covers(&b, &a) && covers(&a[..19_000], &a));
    }
    #[test] fn a_chat_goes_on_from_its_end_or_a_mark() {
        let h = Head { tokens: (0..100).collect(), marks: vec![(40, true, 0), (80, false, 0)], bytes: 0 };
        let longer: Vec<u32> = (0..120).collect();
        assert_eq!((h.keeps(&longer), h.keeps(&longer[..100]), h.keeps(&longer[..50]), h.keeps(&longer[..30]), h.keeps(&[])), (100, 80, 40, 0, 0));
    }
}
