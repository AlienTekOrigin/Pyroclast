// How much page-locked RAM this PC's graphics driver copes with.
//
// On some PCs the driver gives up while a model starts if much RAM is page-locked (issue 48): HIP reports error 719, or the whole PC restarts.
// Nothing tells beforehand. So a start that locks much leaves a note beside the program, and takes it back when the model is ready. If the
// driver gave up, or the PC has restarted since, the next start locks a quarter less, and that stays so. A start that was only closed
// changes nothing. PYROCLAST_LOCK, a number of GiB, comes before all this.
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

const GIB: f64 = (1u64 << 30) as f64;
/// In what the engine says before it ends if the next start will lock less: by that the page knows that another try is worth it.
pub const AGAIN: &str = "please start the model again";
/// Starts that lock less than this are no suspects.
const MUCH: usize = 8 << 30;
/// Bytes that this program has page-locked for the model.
pub static LOCKED: AtomicUsize = AtomicUsize::new(0);
/// How much of that the GPU reads by itself, as the word tables: it is locked whatever the limit, which is only for experts.
static MUST: AtomicUsize = AtomicUsize::new(0);
/// A start that locks much is under way, or the first calculation after it.
static STARTING: AtomicBool = AtomicBool::new(false);
/// The model is ready. A later lock, such as the picture reader, is not a start (issue 162).
static READY: AtomicBool = AtomicBool::new(false);
/// This PC gets less than it could have.
pub static LESS: AtomicBool = AtomicBool::new(false);

/// `most`: GiB that this PC gets at most. `trying`: GiB of a start that has not ended, and when it began, in seconds since 1970.
#[derive(Default, Clone, PartialEq, Debug)]
struct Note { most: Option<f64>, trying: Option<(f64, u64)> }
impl Note {
    fn parse(t: &str) -> Note {
        let mut n = Note::default();
        for l in t.lines() {
            let w: Vec<&str> = l.split_whitespace().collect();
            match w[..] { ["most", g] => n.most = g.parse().ok().filter(|g: &f64| *g >= 0.0), ["trying", g, at] => n.trying = g.parse().ok().zip(at.parse().ok()), _ => {} }
        }
        n
    }
    fn text(&self) -> String {
        let mut t = String::new();
        if let Some(g) = self.most { t += &format!("most {g:.2}\n"); }
        if let Some((g, at)) = self.trying { t += &format!("trying {g:.2} {at}\n"); }
        t
    }
    /// A start with `g` GiB failed.
    fn failed(&mut self, g: f64) { self.most = Some(self.most.map_or(f64::INFINITY, |m| m).min(g * 0.75)); self.trying = None; }
    /// What an unfinished start means, if the PC was switched on at `booted`.
    fn learn(&mut self, booted: u64) { if let Some((g, at)) = self.trying.take() { if at < booted { self.failed(g); } } }
    /// Writes that a start with `g` GiB is under way; after `ready`, the lock is not a start.
    fn starting(&mut self, g: f64, at: u64, ready: bool) -> bool {
        if !ready && g >= MUCH as f64 / GIB { self.trying = Some((g, at)); true } else { false }
    }
}

/// Where a file or folder with notes of the engine lies: beside the program, or in the folder that PYROCLAST_NOTES names. In a container nothing
/// can be written beside the program, and what is written elsewhere is gone with the container.
pub fn notes(name: &str) -> Option<PathBuf> { place(std::env::var_os("PYROCLAST_NOTES").map(PathBuf::from), name) }
fn place(named: Option<PathBuf>, name: &str) -> Option<PathBuf> {
    match named.filter(|d| !d.as_os_str().is_empty()) { Some(d) => Some(d.join(name)), None => Some(std::env::current_exe().ok()?.with_file_name(name)) }
}
fn file() -> Option<PathBuf> { notes("page-lock.txt") }
fn read() -> Note { file().and_then(|f| std::fs::read_to_string(f).ok()).map_or(Note::default(), |t| Note::parse(&t)) }
/// Reaches the drive before it returns: the PC may go down right after. Without a place to write there is no help, but no harm either.
fn write(n: &Note) {
    let Some(f) = file() else { return };
    if *n == Note::default() { let _ = std::fs::remove_file(f); return; }
    use std::io::Write;
    let _ = std::fs::File::create(f).and_then(|mut f| { f.write_all(n.text().as_bytes())?; f.sync_all() });
}
fn now() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs()) }

/// How many of `parts` pieces of `each` bytes to page-lock.
pub fn allow(parts: usize, each: usize) -> usize {
    let had = LOCKED.load(Relaxed);
    MUST.store(had, Relaxed);
    if had + parts * each < MUCH { return parts; }
    let old = read();
    let mut n = old.clone();
    n.learn(now().saturating_sub(crate::win::uptime().unwrap_or(0)));
    let parts = match n.most {
        Some(g) if g * GIB < (had + parts * each) as f64 => {
            if !LESS.swap(true, Relaxed) { crate::logging::warn(format!("page-locking at most {g:.1} GiB of RAM: with more, an earlier start failed on this PC. To try it all again, delete {}", file().map_or(String::new(), |f| f.display().to_string()))); }
            parts.min(((g * GIB) as usize).saturating_sub(had) / each)
        }
        _ => parts,
    };
    let all = had + parts * each;
    if n.starting(all as f64 / GIB, now(), READY.load(Relaxed)) { STARTING.store(true, SeqCst); }
    if n != old { write(&n); }
    parts
}
/// For tests: the driver "gives up" once more than so many GiB are locked.
pub fn pretend() {
    if std::env::var("PYROCLAST_LOCK_FAILS").ok().and_then(|v| v.parse::<f64>().ok()).is_some_and(|g| LOCKED.load(Relaxed) as f64 > g * GIB) { crate::hip::pretend(719); }
}
/// The driver has given up. If that was at a start with much locked RAM: GiB it had, and GiB the next start gets, or None if no less is possible.
pub fn gave_up() -> Option<(f64, Option<f64>)> {
    static TOLD: Told = Told(Mutex::new(None));
    TOLD.once(&STARTING, || {
        let mut n = read();
        let had = LOCKED.load(Relaxed) as f64 / GIB;
        n.failed(had);
        write(&n);
        n.most.map(|m| (had, next(had, m, MUST.load(Relaxed) as f64 / GIB)))
    })
}
/// All loader threads meet the error at once, and the first panic ends the program. So the others wait here until the note is on the drive, and
/// say the same.
struct Told(Mutex<Option<(f64, Option<f64>)>>);
impl Told {
    fn once(&self, starting: &AtomicBool, note: impl FnOnce() -> Option<(f64, Option<f64>)>) -> Option<(f64, Option<f64>)> {
        let mut told = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if starting.swap(false, SeqCst) { *told = note(); }
        *told
    }
}
/// What a start gets after one with `had` GiB failed, if `must` GiB of them were not for experts: `most`, but not less than those.
fn next(had: f64, most: f64, must: f64) -> Option<f64> { if had - must < 0.05 { None } else { Some(most.max(must)) } }
/// The model is ready. From here on closing the program or the PC says nothing, but the driver can still give up at the first calculation.
pub fn ready() { READY.store(true, SeqCst); if STARTING.load(SeqCst) { let mut n = read(); n.trying = None; write(&n); } }
/// The GPU has calculated with all of it: whatever goes wrong later has another cause.
#[inline] pub fn proved() { if STARTING.load(Relaxed) { STARTING.store(false, SeqCst); } }

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn notes_lie_beside_the_program_or_where_they_are_wanted() {
        assert_eq!(place(Some("/notes".into()), "x.txt"), Some(PathBuf::from("/notes").join("x.txt")));
        for none in [None, Some(PathBuf::new())] { assert_eq!(place(none, "x.txt"), Some(std::env::current_exe().unwrap().with_file_name("x.txt"))); }
    }
    #[test] fn a_failed_start_makes_the_next_one_smaller() {
        let mut n = Note::default();
        n.failed(29.0);
        assert_eq!(n, Note { most: Some(21.75), trying: None });
        n.failed(21.75);
        assert_eq!(n.most, Some(21.75 * 0.75));
        n.failed(40.0); // never more again
        assert_eq!(n.most, Some(21.75 * 0.75));
    }
    #[test] fn what_the_gpu_reads_by_itself_stays_locked() {
        assert_eq!(next(29.0, 21.75, 11.2), Some(21.75));
        assert_eq!(next(14.0, 10.5, 11.2), Some(11.2)); // the word table alone
        assert_eq!(next(11.2, 8.4, 11.2), None);        // which was all there was
        assert_eq!(next(16.0, 12.0, 0.0), Some(12.0));
    }
    #[test] fn only_a_restart_of_the_pc_counts() {
        let begun = Note { most: Some(30.0), trying: Some((28.0, 1000)) };
        let mut closed = begun.clone();
        closed.learn(900);
        assert_eq!(closed, Note { most: Some(30.0), trying: None });
        let mut crashed = begun;
        crashed.learn(1100);
        assert_eq!(crashed, Note { most: Some(21.0), trying: None });
    }
    #[test] fn notes_are_read_as_written() {
        for n in [Note::default(), Note { most: Some(21.75), trying: None }, Note { most: None, trying: Some((29.25, 1_798_000_000)) }, Note { most: Some(0.0), trying: Some((8.0, 5)) }] { assert_eq!(Note::parse(&n.text()), n); }
        assert_eq!(Note::parse("most x\nmost\ntrying 5\n\u{0}\nmost -3"), Note::default());
    }
    #[test] fn no_thread_goes_on_before_the_note_is_written() {
        let (told, starting, written) = (Told(Mutex::new(None)), AtomicBool::new(true), AtomicUsize::new(0));
        std::thread::scope(|s| for _ in 0..16 {
            s.spawn(|| {
                let r = told.once(&starting, || { std::thread::sleep(std::time::Duration::from_millis(30)); written.fetch_add(1, SeqCst); Some((72.7, Some(54.5))) });
                assert_eq!((r, written.load(SeqCst)), (Some((72.7, Some(54.5))), 1));
            });
        });
        assert_eq!(Told(Mutex::new(None)).once(&AtomicBool::new(false), || unreachable!()), None); // not at a start
    }
    #[test] fn a_lock_after_ready_is_not_a_start() {
        let mut n = Note { most: Some(23.43), trying: None };
        assert!(!n.starting(23.37, 1000, true));
        assert_eq!(n, Note { most: Some(23.43), trying: None });
        assert!(n.starting(23.37, 1000, false));
        assert_eq!(n.trying, Some((23.37, 1000)));
        assert!(!n.starting(7.0, 1000, false));
        assert_eq!(n.trying, Some((23.37, 1000)));
    }
}
