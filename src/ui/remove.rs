// Deleting a model from this PC. The page names it by its id from our own scan, never by a path. It is first shown which files that means;
// what is deleted then is exactly what was shown, or nothing.
use super::models::{self, Found};
use crate::gguf;
use crate::json::q;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// `files`: what goes, with their sizes. `stays`: helpers beside it that another model may still need. `ticket` stands for this very list.
pub struct Look { pub files: Vec<(PathBuf, u64)>, stays: Vec<String>, pub ticket: String }

/// What belongs to a model: its parts, and the helpers beside it (draft model, picture reader, word table) if no other model can use them.
/// `roots`: the folders that were searched, which are never taken for the folder of one model.
pub fn look(f: &Found, all: &[Found], roots: &[PathBuf]) -> Look {
    let mut files = f.parts.clone();
    let dir = f.file.parent().unwrap_or(Path::new(""));
    let own = |d: &Path| roots.iter().any(|r| d != r && d.starts_with(r)) && !roots.iter().any(|r| r == d);
    let mut dirs = vec![];
    if own(dir) { dirs.push(dir); }
    if let Some(up) = dir.parent().filter(|u| own(dir) && own(u)) { dirs.push(up); }
    let mut helpers: Vec<(PathBuf, u64)> = vec![];
    for d in &dirs {
        for d in [d.to_path_buf(), d.join("engram"), d.join("ngram")] {
            for e in std::fs::read_dir(d).into_iter().flatten().flatten() {
                let n = e.file_name().to_string_lossy().into_owned();
                let l = n.to_lowercase();
                if !(l.ends_with(".gguf") && (gguf::is_companion(&n) || gguf::is_table_name(&n)) || l.ends_with(".gguf_file") && gguf::is_table_name(&n)) { continue; }
                if let Ok(m) = std::fs::metadata(e.path()) { if m.is_file() && !files.iter().chain(&helpers).any(|x| x.0 == e.path()) { helpers.push((e.path(), m.len())); } }
            }
        }
    }
    // the loaders look for helpers beside the model, one folder up and at other models of the same kind
    let needed = all.iter().filter(|o| o.id != f.id).any(|o| o.verdict.kind == f.verdict.kind && f.verdict.kind != models::Kind::Other || dirs.last().is_some_and(|d| o.file.starts_with(d)));
    helpers.sort();
    let mut stays = vec![];
    if needed { stays = helpers.iter().filter(|h| h.0.starts_with(dir)).map(|h| name(&h.0)).collect(); } else { files.extend(helpers); }
    let list: String = files.iter().map(|(p, n)| format!("{} {n}\n", p.display())).collect();
    Look { files, stays, ticket: models::id(Path::new(&list)) }
}
fn name(p: &Path) -> String { p.file_name().unwrap_or_default().to_string_lossy().into_owned() }

impl Look {
    pub fn json(&self, runs: bool) -> String {
        let files: Vec<String> = self.files.iter().map(|(p, n)| format!("{{\"name\":{},\"bytes\":{n}}}", q(&name(p)))).collect();
        let stays: Vec<String> = self.stays.iter().map(|s| q(s)).collect();
        format!("{{\"ticket\":{},\"files\":[{}],\"bytes\":{},\"stays\":[{}],\"runs\":{runs}}}", q(&self.ticket), files.join(","), self.files.iter().map(|f| f.1).sum::<u64>(), stays.join(","))
    }
    /// Deletes the files, and folders that are empty afterwards. If one of them is in use, all stay.
    pub fn delete(&self, roots: &[PathBuf]) -> Result<(), String> {
        // first they all get a name that the search passes over. That fails for a file another program has open, and can be taken back
        let aside = |p: &Path| p.with_file_name(format!(".{}.deleted", name(p)));
        for (i, (p, _)) in self.files.iter().enumerate() {
            if let Err(e) = patient(|| std::fs::rename(p, aside(p))) {
                for (p, _) in &self.files[..i] { let _ = std::fs::rename(aside(p), p); }
                return Err(format!("Nothing was deleted: {} is in use by another program, or you may not change it ({e}).", name(p)));
            }
        }
        let mut left = vec![];
        for (p, _) in &self.files { if let Err(e) = patient(|| std::fs::remove_file(aside(p))) { let _ = std::fs::rename(aside(p), p); left.push(format!("{} ({e})", name(p))); } }
        for (p, _) in &self.files {
            let mut d = p.parent();
            while let Some(x) = d.filter(|x| roots.iter().any(|r| *x != r && x.starts_with(r)) && !roots.iter().any(|r| r == x)) {
                if std::fs::remove_dir(x).is_err() { break; } // only if it is empty
                d = x.parent();
            }
        }
        if left.is_empty() { Ok(()) } else { Err(format!("These could not be deleted: {}.", left.join(", "))) }
    }
}
/// An engine that has just ended gives its files back a moment later.
fn patient(f: impl Fn() -> std::io::Result<()>) -> std::io::Result<()> {
    for _ in 0..10 { match f() { Err(e) if e.kind() != std::io::ErrorKind::NotFound => std::thread::sleep(Duration::from_millis(200)), r => return r } }
    f()
}

#[cfg(test)]
mod tests {
    use super::*;
    use models::{Kind, Verdict};
    /// Files of a few bytes in a folder of their own; the models are made by hand, as a scan of real ones would find them.
    fn place(what: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("pyroclast-ui-{}-{what}", std::process::id())).join("models");
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }
    fn put(p: PathBuf) -> PathBuf { std::fs::create_dir_all(p.parent().unwrap()).unwrap(); std::fs::write(&p, b"1234").unwrap(); p }
    fn model(kind: Kind, parts: &[&PathBuf]) -> Found {
        Found { id: models::id(parts[0]), file: parts[0].clone(), parts: parts.iter().map(|p| (p.to_path_buf(), 4)).collect(), name: "m".into(), title: "m".into(), quant: String::new(), bits: None, bytes: 4, known: None, loras: vec![], pictures: false, verdict: Verdict { kind, ok: true, why: String::new(), detail: String::new() } }
    }
    fn names(l: &Look) -> Vec<String> { l.files.iter().map(|f| name(&f.0)).collect() }

    #[test] fn takes_all_that_belongs_to_the_last_one() {
        let d = place("last");
        let (a, b) = (put(d.join("Q").join("four").join("Q-Q4_K-00001-of-00002.gguf")), put(d.join("Q").join("four").join("Q-Q4_K-00002-of-00002.gguf")));
        put(d.join("Q").join("mmproj-Q.gguf")); put(d.join("Q").join("engram").join("Q-engram.gguf_file"));
        let note = put(d.join("Q").join("four").join("notes.txt"));
        let f = model(Kind::Qwen4, &[&a, &b]);
        let l = look(&f, &[f.clone()], &[d.clone()]);
        assert_eq!(names(&l), ["Q-Q4_K-00001-of-00002.gguf", "Q-Q4_K-00002-of-00002.gguf", "Q-engram.gguf_file", "mmproj-Q.gguf"]);
        l.delete(&[d.clone()]).unwrap();
        // what is not ours to delete stays, and the folder with it
        assert!(note.is_file() && !a.exists() && !b.exists() && !d.join("Q").join("engram").exists() && !d.join("Q").join("mmproj-Q.gguf").exists());
        std::fs::remove_file(note).unwrap();
        let _ = std::fs::remove_dir_all(d.parent().unwrap());
    }
    #[test] fn leaves_what_others_need() {
        let d = place("others");
        let (a, b) = (put(d.join("Q").join("eight").join("Q-Q8_0.gguf")), put(d.join("Q").join("four").join("Q-Q4_K.gguf")));
        let (draft, eyes) = (put(d.join("Q").join("eight").join("mtp-Q.gguf")), put(d.join("Q").join("mmproj-Q.gguf")));
        let (f, g) = (model(Kind::Qwen4, &[&a]), model(Kind::Qwen4, &[&b]));
        let l = look(&f, &[f.clone(), g.clone()], &[d.clone()]);
        assert_eq!((names(&l), l.stays.as_slice()), (vec!["Q-Q8_0.gguf".to_string()], &["mtp-Q.gguf".to_string()][..]));
        l.delete(&[d.clone()]).unwrap();
        assert!(!a.exists() && b.is_file() && draft.is_file() && eyes.is_file());
        // a model of the same kind elsewhere may take its helpers from here; one of another kind cannot, unless it lies in there too
        let far = put(d.join("Other").join("O.gguf"));
        assert_eq!(names(&look(&g, &[g.clone(), model(Kind::Qwen4, &[&far])], &[d.clone()])).len(), 1);
        assert_eq!(names(&look(&g, &[g.clone(), model(Kind::Muse, &[&far])], &[d.clone()])).len(), 2);
        assert_eq!(names(&look(&g, &[g.clone(), model(Kind::Muse, &[&a])], &[d.clone()])).len(), 1);
        let _ = std::fs::remove_dir_all(d.parent().unwrap());
    }
    #[test] fn the_folder_of_all_models_is_nobodys() {
        let d = place("root");
        let (a, eyes) = (put(d.join("M.gguf")), put(d.join("mmproj-M.gguf")));
        let f = model(Kind::Muse, &[&a]);
        let l = look(&f, &[f.clone()], &[d.clone()]);
        assert_eq!(names(&l), ["M.gguf"]);
        l.delete(&[d.clone()]).unwrap();
        assert!(d.is_dir() && eyes.is_file() && !a.exists());
        // the same list again, but the file is gone: an error, and nothing else happens
        assert!(l.delete(&[d.clone()]).is_err() && eyes.is_file());
        let _ = std::fs::remove_dir_all(d.parent().unwrap());
    }
    #[test] fn all_or_nothing() {
        let d = place("whole");
        let (a, b) = (put(d.join("M").join("M-00001-of-00002.gguf")), put(d.join("M").join("M-00002-of-00002.gguf")));
        let l = look(&model(Kind::Muse, &[&a, &b]), &[], &[d.clone()]);
        std::fs::remove_file(&b).unwrap();
        assert!(l.delete(&[d.clone()]).unwrap_err().starts_with("Nothing was deleted"));
        assert!(a.is_file());
        let again = look(&model(Kind::Muse, &[&a]), &[], &[d.clone()]);
        assert_ne!(l.ticket, again.ticket);
        let _ = std::fs::remove_dir_all(d.parent().unwrap());
    }
}
