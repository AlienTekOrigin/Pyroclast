// What Pyroclast says while it runs. A server's lines carry date, time and level; `chat`, `check` and the like, which somebody reads
// as they appear, say the same without them.
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::{SystemTime, UNIX_EPOCH};

static SERVING: AtomicBool = AtomicBool::new(false);
/// From now on every line has date, time and level, and PYROCLAST_LOG_LEVEL counts.
pub fn serving() { SERVING.store(true, Relaxed); }
/// What decides which lines are shown.
pub const LEVEL: &str = "PYROCLAST_LOG_LEVEL";

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Level { Error, Warn, Info, Debug }
impl Level {
    fn name(self) -> &'static str {
        match self { Self::Error => "ERROR", Self::Warn => "WARN", Self::Info => "INFO", Self::Debug => "DEBUG" }
    }
    fn rank(self) -> u8 {
        match self { Self::Error => 0, Self::Warn => 1, Self::Info => 2, Self::Debug => 3 }
    }
}

/// The threshold is `error`, `warn`, `info` (default), or `debug`.
fn threshold() -> Level {
    let wanted = std::env::var(LEVEL).unwrap_or_else(|_| "info".into());
    match wanted.as_str() {
        "error" => Level::Error,
        "warn" | "warning" => Level::Warn,
        "debug" => Level::Debug,
        _ => Level::Info,
    }
}
pub fn enabled(level: Level) -> bool { allows(level, threshold()) }
fn allows(level: Level, wanted: Level) -> bool { level.rank() <= wanted.rank() }

/// A full UTC timestamp, rather than only the time of day.
pub fn timestamp() -> String { format_timestamp(now()) }
fn now() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs()) }

/// One log line: `YYYY-MM-DDTHH:MM:SSZ LEVEL message`.
pub fn line(level: Level, message: impl AsRef<str>) -> String {
    format!("{} {} {}", timestamp(), level.name(), message.as_ref())
}

fn plain(level: Level, message: &str) -> String { format!("  {}{}", if level == Level::Warn { "warning: " } else { "" }, message.trim_start()) }
/// Level and message of a line that `line` made.
fn parts(l: &str) -> Option<(Level, &str)> {
    let (stamp, rest) = l.split_once(' ')?;
    let (name, message) = rest.split_once(' ')?;
    if stamp.len() != 20 || !stamp.ends_with('Z') { return None; }
    [Level::Error, Level::Warn, Level::Info, Level::Debug].into_iter().find(|x| x.name() == name).map(|x| (x, message))
}
/// The line without date, time and level.
pub fn message(l: &str) -> &str { parts(l).map_or(l, |p| p.1) }
/// The lines of an engine's log that the terminal of `serve --ui` shows. What has no level, such as a panic, always counts.
pub fn shown(text: &str) -> String { text.split_inclusive('\n').filter(|l| parts(l).is_none_or(|p| enabled(p.0))).collect() }

fn render(level: Level, message: &str, serving: bool, wanted: Level) -> Option<String> {
    if !allows(level, wanted) { return None; }
    Some(if serving { line(level, message.trim_start()) } else { plain(level, message) })
}

fn emit(level: Level, message: impl AsRef<str>, stderr: bool) {
    let Some(line) = render(level, message.as_ref(), SERVING.load(Relaxed), threshold()) else { return; };
    if stderr { eprintln!("{line}"); } else { println!("{line}"); }
}

pub fn info(message: impl AsRef<str>) { emit(Level::Info, message, false); }
pub fn info_err(message: impl AsRef<str>) { emit(Level::Info, message, true); }
pub fn warn(message: impl AsRef<str>) { emit(Level::Warn, message, true); }
pub fn error(message: impl AsRef<str>) { emit(Level::Error, message, true); }
/// What goes wrong with a single request stays beside the other lines about requests: the page looks for the reason of a crash in the other log.
pub fn request_warn(message: impl AsRef<str>) { emit(Level::Warn, message, false); }
pub fn debug(message: impl AsRef<str>) { emit(Level::Debug, message, false); }

/// Convert days since the Unix epoch to a Gregorian date without dependencies.
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let mut year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = mp + if mp < 10 { 3 } else { -9 };
    if month <= 2 { year += 1; }
    (year, month as u32, day as u32)
}

fn format_timestamp(seconds: u64) -> String {
    let days = (seconds / 86_400) as i64;
    let seconds = seconds % 86_400;
    let (year, month, day) = civil_from_days(days);
    format!("{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z", seconds / 3_600, (seconds / 60) % 60, seconds % 60)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestamps_are_full_utc() {
        assert_eq!(format_timestamp(0), "1970-01-01T00:00:00Z");
        assert_eq!(format_timestamp(86_400), "1970-01-02T00:00:00Z");
        assert_eq!(format_timestamp(946_684_800), "2000-01-01T00:00:00Z");
        assert_eq!(format_timestamp(946_684_800 + 12 * 3_600 + 34 * 60 + 56), "2000-01-01T12:34:56Z");
        assert_eq!(format_timestamp(1_709_164_800), "2024-02-29T00:00:00Z");
        assert_eq!(format_timestamp(1_798_848_000), "2027-01-02T00:00:00Z");
    }

    #[test]
    fn a_line_can_be_taken_apart() {
        let l = line(Level::Warn, "RAM is short");
        assert_eq!((message(&l), message("thread 'main' panicked at x")), ("RAM is short", "thread 'main' panicked at x"));
        assert!(parts("15:20:51Z read 3 of 3 tokens").is_none() && parts("").is_none());
        let text = format!("{}\nno level\n{}\n", line(Level::Error, "a"), line(Level::Debug, "b"));
        assert!(shown(&text).ends_with(" ERROR a\nno level\n"));
        assert_eq!((plain(Level::Info, "  ready"), plain(Level::Warn, "short")), ("  ready".into(), "  warning: short".into()));
    }

    #[test]
    fn lines_have_a_level_and_message() {
        assert!(line(Level::Info, "ready").ends_with(" INFO ready"));
        assert!(line(Level::Warn, "careful").ends_with(" WARN careful"));
        assert!(allows(Level::Error, Level::Error));
        assert!(!allows(Level::Info, Level::Error));
        assert!(allows(Level::Debug, Level::Debug));
        assert!(!allows(Level::Debug, Level::Info));
    }

    #[test]
    fn filtering_applies_to_plain_output() {
        assert!(render(Level::Info, "ready", false, Level::Error).is_none());
        assert!(render(Level::Info, "ready", false, Level::Info).is_some());
        assert!(render(Level::Debug, "detail", true, Level::Info).is_none());
        assert!(render(Level::Warn, "careful", false, Level::Warn).is_some());
    }
}
