// Stall telemetry for `serve`: per-token gaps with kind labels, phase timers, and host context.
// Slow events are one JSON line on stdout. Token text is never recorded.
use crate::json::q;
use crate::prompt::TokenKind;
use std::io::Write;
use std::sync::mpsc::{channel, Sender};
use std::sync::OnceLock;
use std::time::Instant;

/// Log one JSON line for a gap strictly longer than this.
pub const GAP_LOG_MS: f64 = 500.0;
/// Log one JSON line for a phase strictly longer than this.
pub const PHASE_LOG_MS: f64 = 1000.0;
const TOP_GAPS: usize = 5;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gap {
    pub ms: f64,
    pub kind: TokenKind,
    /// Zero-based index of the later token of the pair.
    pub token: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct KindSummary {
    pub tokens: u64,
    pub gaps_gt_500: u64,
    pub max_gap_ms: f64,
}

/// Per-request gap summary. Percentiles use nearest rank.
#[derive(Clone, Debug, PartialEq)]
pub struct Summary {
    pub tokens: u64,
    pub gaps: u64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub max_ms: f64,
    pub gt_500: u64,
    pub gt_1000: u64,
    pub gt_2000: u64,
    pub gt_5000: u64,
    pub stall_ms_gt_500: f64,
    pub gaps_gt_500_per_min: f64,
    pub stall_s_gt_500_per_min: f64,
    pub gaps_gt_500_per_1k_tokens: f64,
    pub top: Vec<Gap>,
    pub by_kind: [(TokenKind, KindSummary); 3],
}

impl Summary {
    /// The gap summary as a JSON object.
    pub fn json(&self) -> String {
        let top: Vec<String> = self.top.iter()
            .map(|g| format!("{{\"ms\":{:.3},\"kind\":{},\"token\":{}}}", g.ms, q(g.kind.as_str()), g.token))
            .collect();
        let by_kind: Vec<String> = self.by_kind.iter()
            .map(|(kind, s)| format!("{}:{{\"tokens\":{},\"gaps_gt_500ms\":{},\"max_gap_ms\":{:.3}}}", q(kind.as_str()), s.tokens, s.gaps_gt_500, s.max_gap_ms))
            .collect();
        format!("{{\"tokens\":{},\"gaps\":{},\"p50_ms\":{:.3},\"p95_ms\":{:.3},\"p99_ms\":{:.3},\"max_ms\":{:.3},\"gt_500ms\":{},\"gt_1000ms\":{},\"gt_2000ms\":{},\"gt_5000ms\":{},\"stall_ms_gt_500\":{:.3},\"gaps_gt_500_per_min\":{:.3},\"stall_s_gt_500_per_min\":{:.3},\"gaps_gt_500_per_1k_tokens\":{:.3},\"top\":[{}],\"by_kind\":{{{}}}}}",
            self.tokens, self.gaps, self.p50_ms, self.p95_ms, self.p99_ms, self.max_ms, self.gt_500, self.gt_1000, self.gt_2000, self.gt_5000,
            self.stall_ms_gt_500, self.gaps_gt_500_per_min, self.stall_s_gt_500_per_min, self.gaps_gt_500_per_1k_tokens, top.join(","), by_kind.join(","))
    }
}

/// Records the time of each generated token and the gap since the previous one.
pub struct Recorder {
    last: Option<Instant>,
    tokens: u64,
    gaps: Vec<Gap>,
    kind_tokens: [u64; 3],
}

impl Recorder {
    pub fn new() -> Recorder {
        Recorder { last: None, tokens: 0, gaps: Vec::new(), kind_tokens: [0; 3] }
    }
    /// Records one generated token. Returns the gap when it is strictly longer than `GAP_LOG_MS`.
    pub fn token(&mut self, now: Instant, kind: TokenKind) -> Option<Gap> {
        let index = self.tokens;
        self.tokens += 1;
        self.kind_tokens[kind.index()] += 1;
        let last = self.last.replace(now)?;
        let gap = Gap { ms: now.saturating_duration_since(last).as_secs_f64() * 1000.0, kind, token: index };
        self.gaps.push(gap);
        (gap.ms > GAP_LOG_MS).then_some(gap)
    }
    /// `decode_ms` is the time from the first token to the end of generation.
    pub fn summary(&self, decode_ms: f64) -> Summary {
        let mut sorted: Vec<f64> = self.gaps.iter().map(|g| g.ms).collect();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let percentile = |p: f64| -> f64 {
            if sorted.is_empty() { return 0.0; }
            let rank = ((p / 100.0) * sorted.len() as f64).ceil().max(1.0) as usize;
            sorted[rank.min(sorted.len()) - 1]
        };
        let count = |limit: f64| self.gaps.iter().filter(|g| g.ms > limit).count() as u64;
        let (gt_500, gt_1000, gt_2000, gt_5000) = (count(500.0), count(1000.0), count(2000.0), count(5000.0));
        let stall_ms_gt_500: f64 = self.gaps.iter().filter(|g| g.ms > GAP_LOG_MS).map(|g| g.ms).sum();
        let decode_s = (decode_ms / 1000.0).max(0.0);
        let per_min = |n: f64| if decode_s > 0.0 { n / decode_s * 60.0 } else { 0.0 };
        let mut top: Vec<Gap> = self.gaps.iter().copied().filter(|g| g.ms > 0.0).collect();
        top.sort_by(|a, b| b.ms.total_cmp(&a.ms).then(a.token.cmp(&b.token)));
        top.truncate(TOP_GAPS);
        let by_kind = TokenKind::ALL.map(|kind| {
            let i = kind.index();
            let gaps_gt_500 = self.gaps.iter().filter(|g| g.kind == kind && g.ms > GAP_LOG_MS).count() as u64;
            let max_gap_ms = self.gaps.iter().filter(|g| g.kind == kind).map(|g| g.ms).fold(0.0, f64::max);
            (kind, KindSummary { tokens: self.kind_tokens[i], gaps_gt_500, max_gap_ms })
        });
        Summary {
            tokens: self.tokens,
            gaps: self.gaps.len() as u64,
            p50_ms: percentile(50.0),
            p95_ms: percentile(95.0),
            p99_ms: percentile(99.0),
            max_ms: sorted.last().copied().unwrap_or(0.0),
            gt_500, gt_1000, gt_2000, gt_5000, stall_ms_gt_500,
            gaps_gt_500_per_min: per_min(gt_500 as f64),
            stall_s_gt_500_per_min: per_min(stall_ms_gt_500 / 1000.0),
            gaps_gt_500_per_1k_tokens: if self.tokens > 0 { gt_500 as f64 / self.tokens as f64 * 1000.0 } else { 0.0 },
            top, by_kind,
        }
    }
}

/// Host state around a slow gap or phase. Missing values are `null`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Host {
    pub mem_available_mb: Option<f64>,
    pub swap_used_mb: Option<f64>,
    pub swap_total_mb: Option<f64>,
    pub vm_swap_mb: Option<f64>,
    pub majflt: Option<u64>,
    pub psi_mem_avg300: Option<f64>,
    pub psi_io_avg300: Option<f64>,
    pub load1: Option<f64>,
    pub gpu_busy_pct: Option<f64>,
}

impl Host {
    pub fn capture() -> Host {
        #[cfg(target_os = "linux")]
        {
            let meminfo = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
            let (mem_available_mb, swap_used_mb, swap_total_mb) = parse_meminfo(&meminfo);
            Host {
                mem_available_mb, swap_used_mb, swap_total_mb,
                vm_swap_mb: std::fs::read_to_string("/proc/self/status").ok().and_then(|s| parse_vmswap(&s)),
                majflt: std::fs::read_to_string("/proc/self/stat").ok().and_then(|s| parse_majflt(&s)),
                psi_mem_avg300: std::fs::read_to_string("/proc/pressure/memory").ok().and_then(|s| parse_psi_avg300(&s)),
                psi_io_avg300: std::fs::read_to_string("/proc/pressure/io").ok().and_then(|s| parse_psi_avg300(&s)),
                load1: std::fs::read_to_string("/proc/loadavg").ok().and_then(|s| s.split_whitespace().next()?.parse().ok()),
                gpu_busy_pct: gpu_busy(),
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            Host::default()
        }
    }
    pub fn json(&self) -> String {
        let f = |v: Option<f64>, d: usize| v.map_or("null".to_string(), |x| format!("{:.*}", d, x));
        let u = |v: Option<u64>| v.map_or("null".to_string(), |x| x.to_string());
        format!("{{\"mem_available_mb\":{},\"swap_used_mb\":{},\"swap_total_mb\":{},\"vm_swap_mb\":{},\"majflt\":{},\"psi_mem_avg300\":{},\"psi_io_avg300\":{},\"load1\":{},\"gpu_busy_pct\":{}}}",
            f(self.mem_available_mb, 1), f(self.swap_used_mb, 1), f(self.swap_total_mb, 1), f(self.vm_swap_mb, 1), u(self.majflt),
            f(self.psi_mem_avg300, 2), f(self.psi_io_avg300, 2), f(self.load1, 2), f(self.gpu_busy_pct, 1))
    }
}

fn parse_meminfo(s: &str) -> (Option<f64>, Option<f64>, Option<f64>) {
    let kb = |key: &str| s.lines().find_map(|l| {
        let mut p = l.split_whitespace();
        if p.next()? == key { p.next()?.parse::<f64>().ok().map(|k| k / 1024.0) } else { None }
    });
    let total = kb("SwapTotal:");
    let used = total.zip(kb("SwapFree:")).map(|(t, f)| (t - f).max(0.0));
    (kb("MemAvailable:"), used, total)
}
fn parse_vmswap(s: &str) -> Option<f64> {
    s.lines().find_map(|l| {
        let mut p = l.split_whitespace();
        if p.next()? == "VmSwap:" { p.next()?.parse::<f64>().ok().map(|k| k / 1024.0) } else { None }
    })
}
fn parse_majflt(s: &str) -> Option<u64> {
    // Field 12 of /proc/<pid>/stat. After the command in parentheses, field 3 is the first token.
    s.rsplit_once(')')?.1.split_whitespace().nth(9)?.parse().ok()
}
fn parse_psi_avg300(s: &str) -> Option<f64> {
    s.lines().find(|l| l.starts_with("some "))?.split_whitespace().find_map(|f| f.strip_prefix("avg300=")?.parse().ok())
}
#[cfg(target_os = "linux")]
fn gpu_busy() -> Option<f64> {
    let mut paths: Vec<_> = std::fs::read_dir("/sys/class/drm").ok()?.filter_map(|e| e.ok()).map(|e| e.path().join("device/gpu_busy_percent")).collect();
    paths.sort();
    paths.iter().find_map(|p| std::fs::read_to_string(p).ok()?.trim().parse().ok())
}

pub fn gap_json(id: &str, slot: usize, gap: Gap, token_ms: f64, host: &Host) -> String {
    format!("{{\"stall\":\"gap\",\"request\":{},\"slot\":{},\"phase\":\"decode\",\"token_index\":{},\"kind\":{},\"gap_ms\":{:.3},\"token_ms\":{:.3},\"host\":{}}}",
        q(id), slot, gap.token, q(gap.kind.as_str()), gap.ms, token_ms, host.json())
}
/// `extra` is a comma-prefixed JSON field list, or empty.
pub fn phase_json(id: &str, slot: usize, phase: &str, ms: f64, extra: &str, host: &Host) -> String {
    format!("{{\"stall\":\"phase\",\"request\":{},\"slot\":{},\"phase\":{},\"ms\":{:.3}{},\"host\":{}}}", q(id), slot, q(phase), ms, extra, host.json())
}
enum Log {
    Gap { id: String, slot: usize, gap: Gap, token_ms: f64 },
    Phase { id: String, slot: usize, phase: &'static str, ms: f64, extra: String },
    Summary { line: String, done: Sender<()> },
}

/// The logger thread takes host snapshots and does stdout I/O, so the engine thread never
/// waits on a log line between timing checkpoints.
fn log_sender() -> &'static Sender<Log> {
    static TX: OnceLock<Sender<Log>> = OnceLock::new();
    TX.get_or_init(|| {
        let (tx, rx) = channel::<Log>();
        let _ = std::thread::Builder::new().name("stall log".into()).spawn(move || {
            let mut out = std::io::stdout();
            for ev in rx {
                let line = match ev {
                    Log::Gap { id, slot, gap, token_ms } => gap_json(&id, slot, gap, token_ms, &Host::capture()),
                    Log::Phase { id, slot, phase, ms, extra } => phase_json(&id, slot, phase, ms, &extra, &Host::capture()),
                    Log::Summary { line, done } => {
                        let _ = writeln!(out, "{line}");
                        let _ = out.flush();
                        let _ = done.send(());
                        continue;
                    }
                };
                let _ = writeln!(out, "{line}");
                let _ = out.flush();
            }
        });
        tx
    })
}
pub fn log_gap(id: &str, slot: usize, gap: Gap, token_ms: f64) {
    let _ = log_sender().send(Log::Gap { id: id.to_string(), slot, gap, token_ms });
}
pub fn log_phase(id: &str, slot: usize, phase: &'static str, ms: f64, extra: String) {
    let _ = log_sender().send(Log::Phase { id: id.to_string(), slot, phase, ms, extra });
}
/// Writes the summary after all earlier slow-event lines, then returns.
pub fn log_summary(line: String) {
    let (done, wait) = channel();
    if log_sender().send(Log::Summary { line, done }).is_ok() { let _ = wait.recv(); }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::J;
    use std::time::Duration;

    #[test]
    fn gaps_summary_and_rates() {
        let base = Instant::now();
        let mut rec = Recorder::new();
        assert!(rec.token(base, TokenKind::Reasoning).is_none());
        assert!(rec.token(base + Duration::from_millis(100), TokenKind::Text).is_none());
        let g1 = rec.token(base + Duration::from_millis(700), TokenKind::Reasoning).unwrap();
        assert_eq!(g1.ms, 600.0);
        let g2 = rec.token(base + Duration::from_millis(1800), TokenKind::Text).unwrap();
        assert_eq!(g2.ms, 1100.0);
        let g3 = rec.token(base + Duration::from_millis(3900), TokenKind::ToolCall).unwrap();
        assert_eq!(g3.ms, 2100.0);
        let g4 = rec.token(base + Duration::from_millis(9000), TokenKind::Text).unwrap();
        assert_eq!(g4.ms, 5100.0);
        assert_eq!(rec.token(base + Duration::from_millis(9050), TokenKind::Text), None);
        let s = rec.summary(10_000.0);
        assert_eq!((s.tokens, s.gaps), (7, 6));
        assert_eq!((s.p50_ms, s.p95_ms, s.p99_ms, s.max_ms), (600.0, 5100.0, 5100.0, 5100.0));
        assert_eq!((s.gt_500, s.gt_1000, s.gt_2000, s.gt_5000), (4, 3, 2, 1));
        assert_eq!(s.stall_ms_gt_500, 8900.0);
        assert_eq!(s.gaps_gt_500_per_min, 24.0);
        assert!((s.stall_s_gt_500_per_min - 53.4).abs() < 1e-9);
        assert!((s.gaps_gt_500_per_1k_tokens - 4000.0 / 7.0).abs() < 1e-9);
        assert_eq!(s.top.len(), 5);
        assert_eq!((s.top[0].ms, s.top[0].kind, s.top[0].token), (5100.0, TokenKind::Text, 5));
        let by = |k: TokenKind| s.by_kind.iter().find(|(kind, _)| *kind == k).unwrap().1;
        assert_eq!(by(TokenKind::Reasoning), KindSummary { tokens: 2, gaps_gt_500: 1, max_gap_ms: 600.0 });
        assert_eq!(by(TokenKind::Text), KindSummary { tokens: 4, gaps_gt_500: 2, max_gap_ms: 5100.0 });
        assert_eq!(by(TokenKind::ToolCall), KindSummary { tokens: 1, gaps_gt_500: 1, max_gap_ms: 2100.0 });
        assert!(J::parse(&s.json()).is_ok());
    }

    #[test]
    fn empty_and_single_token() {
        let base = Instant::now();
        let mut rec = Recorder::new();
        let s = rec.summary(0.0);
        assert_eq!((s.tokens, s.gaps, s.max_ms, s.gt_500), (0, 0, 0.0, 0));
        assert!(J::parse(&s.json()).is_ok());
        rec.token(base, TokenKind::Text);
        let s = rec.summary(0.0);
        assert_eq!((s.tokens, s.gaps, s.max_ms), (1, 0, 0.0));
        assert_eq!(s.gaps_gt_500_per_min, 0.0);
    }

    #[test]
    fn host_parsers_and_json() {
        let mem = "MemTotal:       65000000 kB\nMemAvailable:    1976320 kB\nSwapTotal:       8388608 kB\nSwapFree:        2621440 kB\n";
        let (avail, used, total) = parse_meminfo(mem);
        assert_eq!(avail, Some(1930.0));
        assert_eq!(total, Some(8192.0));
        assert_eq!(used, Some(5632.0));
        assert_eq!(parse_vmswap("Name:\tpyroclast\nVmSwap:\t  1280 kB\n"), Some(1.25));
        let stat = "123 (pyroclast) S 1 2 3 4 5 6 7 8 42 99";
        assert_eq!(parse_majflt(stat), Some(42));
        assert_eq!(parse_psi_avg300("some avg10=0.00 avg60=0.50 avg300=2.40 total=123\nfull avg10=0.00 avg60=0.00 avg300=0.10 total=1\n"), Some(2.4));
        let host = Host { mem_available_mb: avail, swap_used_mb: used, swap_total_mb: total, vm_swap_mb: Some(1.25), majflt: Some(42), psi_mem_avg300: Some(2.4), psi_io_avg300: Some(2.7), load1: Some(2.47), gpu_busy_pct: None };
        assert!(J::parse(&host.json()).is_ok());
        assert!(J::parse(&Host::default().json()).is_ok());
    }

    #[test]
    fn event_lines_are_json_and_have_no_text() {
        let base = Instant::now();
        let mut rec = Recorder::new();
        rec.token(base, TokenKind::Reasoning);
        let gap = rec.token(base + Duration::from_millis(777), TokenKind::ToolCall).unwrap();
        let host = Host::default();
        let g = gap_json("req-1", 2, gap, 1234.5, &host);
        assert!(J::parse(&g).is_ok());
        assert!(g.contains("\"slot\":2") && g.contains("\"kind\":\"tool_call\"") && g.contains("\"token_index\":1"));
        let p = phase_json("req-1", 2, "prefill", 1500.0, ",\"fresh_tokens\":100", &host);
        assert!(J::parse(&p).is_ok());
        assert!(p.contains("\"slot\":2") && p.contains("\"phase\":\"prefill\"") && p.contains("\"fresh_tokens\":100"));
    }
}
