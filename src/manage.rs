// Native CLI management: start, stop, status, restart and update. Pure std Rust: no Python script is needed, and
// downloads use the system's curl. Paths and archives follow install.sh and install.ps1.
use crate::json::{q, J};
use crate::ui::{pc, settings};
use std::collections::{BTreeSet, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const DEFAULT_REPO: &str = "AlienTekOrigin/Pyroclast";
const UI_PORT: u16 = 8090;
/// The download for this system, and the program in it.
pub(crate) const ASSET: &str = if cfg!(windows) { "pyroclast-windows-x64.zip" } else { "pyroclast-linux-x64.tar.gz" };
const PROGRAM: &str = if cfg!(windows) { "pyroclast.exe" } else { "pyroclast" };

/// Dispatches one of the native management commands.
pub fn run(argv: &[String]) -> Result<(), String> {
    let Some(cmd) = argv.first().map(String::as_str) else { return Err("a command is needed".into()) };
    let args = &argv[1..];
    match cmd {
        "start" => start(args),
        "stop" => stop(args),
        "status" => status(args),
        "restart" => restart(args),
        "update" => update(args),
        _ => Err(format!("unknown command {cmd}")),
    }
}

#[derive(Default, Debug, PartialEq)]
struct StartArgs { name: Option<String>, model: Option<String>, given: Vec<String> }

fn parse_port(v: &str) -> Result<u16, String> {
    v.split(',').next().unwrap_or("").trim().parse::<u16>().map_err(|_| format!("--port: '{v}' is not a port"))
}

/// Splits `start [NAME] [--model MODEL] [engine options...]` into the label, model and engine options.
fn parse_start_args(args: &[String]) -> Result<StartArgs, String> {
    let mut i = 0;
    let mut name = None;
    if args.first().is_some_and(|a| !a.starts_with('-')) { name = Some(args[0].clone()); i = 1; }
    let mut model = None;
    let mut given = vec![];
    while i < args.len() {
        let a = &args[i];
        if a == "--model" || a == "-m" {
            let v = args.get(i + 1).ok_or_else(|| format!("{a} needs a value"))?;
            model = Some(v.clone());
            i += 2;
        } else if let Some(v) = a.strip_prefix("--model=") {
            if v.is_empty() { return Err("--model needs a value".into()); }
            model = Some(v.to_string());
            i += 1;
        } else {
            given.push(a.clone());
            i += 1;
        }
    }
    Ok(StartArgs { name, model, given })
}

fn opt_value(args: &[String], key: &str) -> Option<String> {
    let flag = format!("--{key}");
    let eq = format!("--{key}=");
    for i in 0..args.len() {
        if args[i] == flag { return args.get(i + 1).cloned(); }
        if let Some(v) = args[i].strip_prefix(&eq) { return Some(v.to_string()); }
    }
    None
}

/// Where the server described by a command line answers: (host, port).
fn address_of(args: &[String]) -> (String, u16) {
    let bind = opt_value(args, "bind").unwrap_or_else(|| "127.0.0.1".into());
    let host = if matches!(bind.as_str(), "0.0.0.0" | "::" | "localhost") { "127.0.0.1".to_string() } else { bind };
    let port = opt_value(args, "port").and_then(|v| parse_port(&v).ok()).unwrap_or(8083);
    (host, port)
}

/// Whether --ui was switched on in this command line (--ui, --ui on, or --ui=on).
fn ui_enabled(args: &[String]) -> bool {
    let mut on = false;
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "--ui" {
            match args.get(i + 1).map(String::as_str) {
                Some("off") => { on = false; i += 2; continue; }
                Some("on") => { on = true; i += 2; continue; }
                _ => { on = true; }
            }
        } else if let Some(v) = a.strip_prefix("--ui=") {
            on = v != "off";
        }
        i += 1;
    }
    on
}

fn redact(args: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(args.len());
    let mut hide = false;
    for a in args {
        if hide { out.push("...".into()); hide = false; continue; }
        if a == "--api-key" { out.push(a.clone()); hide = true; }
        else if a.starts_with("--api-key=") { out.push("--api-key=...".into()); }
        else { out.push(a.clone()); }
    }
    out
}

fn shown(args: &[String]) -> String {
    redact(args).iter().map(|x| if x.is_empty() || x.contains(' ') { format!("{x:?}") } else { x.clone() }).collect::<Vec<_>>().join(" ")
}

fn extract_api_key(args: &[String]) -> Option<String> {
    for i in 0..args.len() {
        if args[i] == "--api-key" {
            if let Some(v) = args.get(i + 1).filter(|v| *v != "...") { return Some((*v).clone()); }
        } else if let Some(v) = args[i].strip_prefix("--api-key=") {
            if !v.is_empty() && v != "..." { return Some(v.to_string()); }
        }
    }
    None
}

/// The options without the key, which goes to the server another way: whoever uses this PC can read command lines.
fn without_key(args: &[String]) -> Vec<String> {
    let (mut out, mut skip) = (vec![], false);
    for a in args {
        if std::mem::take(&mut skip) || a.starts_with("--api-key=") { continue; }
        if a == "--api-key" { skip = true; continue; }
        out.push(a.clone());
    }
    out
}
/// Whether `args`, as they are kept, belong to a server with a key. The key itself is not kept.
fn had_key(args: &[String]) -> bool { args.iter().any(|a| a == "--api-key" || a.starts_with("--api-key=")) }

/// The options after `restart`: new ones replace the `old` ones, but a key alone only joins them, because it is the one thing that is not kept.
fn options_again(given: &[String], old: &[String]) -> Vec<String> {
    if !without_key(given).is_empty() { return given.to_vec(); }
    let mut all = clean_restart_args(old);
    all.extend_from_slice(given);
    all
}
/// A server that asked for a key must not come back open to everybody. `given`: the options it starts with.
fn keeps_its_key(given: &[String], asked: bool) -> Result<(), String> {
    if !asked || extract_api_key(given).is_some() || env_text("PYROCLAST_API_KEY").is_some() || crate::ui::saved_key()?.is_some() { return Ok(()); }
    Err("This server was started with an API key, which is not kept. Name it again with --api-key KEY, for example pyroclast restart --api-key KEY. To go on without a key: pyroclast stop, then pyroclast start".into())
}

fn clean_restart_args(args: &[String]) -> Vec<String> {
    let mut out = vec![];
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--api-key" {
            if args.get(i + 1).map(String::as_str) == Some("...") { i += 2; continue; }
        }
        if args[i] == "--api-key=..." { i += 1; continue; }
        out.push(args[i].clone());
        i += 1;
    }
    out
}

fn env_path(name: &str) -> Option<PathBuf> {
    std::env::var_os(name).filter(|v| !v.is_empty()).map(PathBuf::from)
}

fn env_text(name: &str) -> Option<String> {
    std::env::var(name).ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

fn user_home() -> PathBuf {
    #[cfg(windows)]
    { std::env::var_os("USERPROFILE").filter(|v| !v.is_empty()).map(PathBuf::from).unwrap_or_else(|| PathBuf::from(".")) }
    #[cfg(not(windows))]
    { std::env::var_os("HOME").filter(|v| !v.is_empty()).map(PathBuf::from).unwrap_or_else(|| PathBuf::from(".")) }
}

/// Where install.sh / install.ps1 puts Pyroclast: PYROCLAST_HOME, or the platform's per-user data folder.
fn install_home() -> PathBuf {
    if let Some(d) = env_path("PYROCLAST_HOME") { return d; }
    #[cfg(windows)]
    {
        if let Some(d) = env_path("LOCALAPPDATA") { return d.join("Pyroclast"); }
        return user_home().join("AppData").join("Local").join("Pyroclast");
    }
    #[cfg(not(windows))]
    {
        let base = env_path("XDG_DATA_HOME").unwrap_or_else(|| user_home().join(".local").join("share"));
        base.join("pyroclast")
    }
}

/// Where settings.json, logs/ and run/ live: PYROCLAST_HOME, a source checkout around the program, or the install folder.
fn data_dir() -> PathBuf {
    if let Some(d) = env_path("PYROCLAST_HOME") { return d; }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(root) = exe.ancestors().skip(1).find(|d| d.join("pyroclast.sh").is_file() || d.join("pyroclast.ps1").is_file()) {
            return root.to_path_buf();
        }
    }
    install_home()
}

/// Where the `pyroclast` link lives on Linux: PYROCLAST_BIN, or $HOME/.local/bin.
#[cfg(unix)]
fn bin_dir() -> PathBuf {
    if let Some(d) = env_path("PYROCLAST_BIN") { return d; }
    user_home().join(".local").join("bin")
}

fn default_repo() -> String { env_text("PYROCLAST_REPO").unwrap_or_else(|| DEFAULT_REPO.to_string()) }

fn release_feed(tag: &str) -> String {
    format!("https://github.com/{}/releases/download/{}", default_repo(), with_v(tag))
}

fn feed_url_for(tag: &str) -> String {
    env_text("PYROCLAST_FEED").map(|f| f.trim_end_matches('/').to_string()).unwrap_or_else(|| release_feed(tag))
}

/// Options from settings.json, filtered to known names and plain values, without overriding the command line.
fn settings_opts(root: &Path, name_key: &str, given: &[String]) -> Vec<String> {
    let flat = settings::args(&settings::load(root, name_key));
    let mut have: HashSet<String> = HashSet::new();
    for x in given {
        if let Some(rest) = x.strip_prefix("--") { have.insert(rest.split('=').next().unwrap_or(rest).to_string()); }
    }
    let mut out = vec![];
    let mut i = 0;
    while i + 1 < flat.len() {
        let k = flat[i].strip_prefix("--").unwrap_or(&flat[i]).to_string();
        if !have.contains(&k) { out.push(flat[i].clone()); out.push(flat[i + 1].clone()); }
        i += 2;
    }
    out
}

#[derive(Clone, Debug)]
struct RunState { pid: u32, name: Option<String>, model: Option<String>, host: String, port: u16, args: Vec<String> }

fn run_path() -> PathBuf { data_dir().join("run").join("server.json") }
fn ui_run_path() -> PathBuf { data_dir().join("run").join("ui.json") }

fn read_run_state() -> Option<RunState> {
    let text = fs::read_to_string(run_path()).ok()?;
    let j = J::parse(text.trim()).ok()?;
    let pid = j.get("pid").and_then(J::num).map(|n| n as u32)?;
    let text_field = |key: &str| j.get(key).and_then(J::str).filter(|s| !s.is_empty()).map(str::to_string);
    let args = j.get("args").map(|a| a.arr().iter().filter_map(J::str).map(str::to_string).collect()).unwrap_or_default();
    Some(RunState {
        pid,
        name: text_field("name"),
        model: text_field("model"),
        host: j.get("host").and_then(J::str).filter(|s| !s.is_empty()).map(str::to_string).unwrap_or_else(|| "127.0.0.1".into()),
        port: j.get("port").and_then(J::num).map(|n| n as u16).unwrap_or(8083),
        args,
    })
}

#[derive(Clone, Debug)]
struct UiState { pid: u32, host: String, port: u16 }

fn read_ui_state() -> Option<UiState> {
    let text = fs::read_to_string(ui_run_path()).ok()?;
    let j = J::parse(text.trim()).ok()?;
    let pid = j.get("pid").and_then(J::num).map(|n| n as u32)?;
    Some(UiState {
        pid,
        host: j.get("host").and_then(J::str).filter(|s| !s.is_empty()).map(str::to_string).unwrap_or_else(|| "127.0.0.1".into()),
        port: j.get("port").and_then(J::num).map(|n| n as u16).unwrap_or(UI_PORT),
    })
}

fn run_ui_json(pid: u32, host: &str, port: u16) -> String {
    format!("{{\"pid\":{},\"host\":{},\"port\":{}}}\n", pid, q(host), port)
}

fn write_ui_state(pid: u32, host: &str, port: u16) -> Result<(), String> {
    write_private(&ui_run_path(), &run_ui_json(pid, host, port))
}

fn write_private(path: &Path, body: &str) -> Result<(), String> {
    if let Some(p) = path.parent() { fs::create_dir_all(p).map_err(|e| format!("{}: {e}", p.display()))?; }
    let mut o = OpenOptions::new();
    o.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        o.mode(0o600);
    }
    let mut f = o.open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
    }
    f.write_all(body.as_bytes()).map_err(|e| format!("{}: {e}", path.display()))
}

fn write_run_state(st: &RunState) -> Result<(), String> {
    let args: Vec<String> = st.args.iter().map(|a| q(a)).collect();
    let body = format!("{{\"pid\":{},\"name\":{},\"model\":{},\"host\":{},\"port\":{},\"args\":[{}]}}\n",
        st.pid, q(st.name.as_deref().unwrap_or("")), q(st.model.as_deref().unwrap_or("")), q(&st.host), st.port, args.join(","));
    write_private(&run_path(), &body)
}

#[derive(Clone, Debug)]
struct Srv { pid: u32, args: Vec<String> }

fn is_serve_cmdline(args: &[String]) -> bool { args.get(1).map(String::as_str) == Some("serve") }
fn is_ui_cmdline(args: &[String]) -> bool { args.get(1).map(String::as_str) == Some("ui") }

#[cfg(target_os = "linux")]
fn processes(role: fn(&[String]) -> bool) -> Vec<Srv> {
    let mut out = vec![];
    let me = std::process::id();
    if let Ok(rd) = fs::read_dir("/proc") {
        for e in rd.flatten() {
            let Some(pid) = e.file_name().to_str().and_then(|s| s.parse::<u32>().ok()) else { continue };
            if pid == me || !pc::is_us(pid) { continue; }
            let Ok(raw) = fs::read(format!("/proc/{pid}/cmdline")) else { continue };
            let args: Vec<String> = raw.split(|b| *b == 0).filter(|b| !b.is_empty()).map(|b| String::from_utf8_lossy(b).into_owned()).collect();
            if role(&args) { out.push(Srv { pid, args }); }
        }
    }
    out.sort_by_key(|s| s.pid);
    out
}

#[cfg(target_os = "linux")]
fn servers() -> Vec<Srv> { processes(is_serve_cmdline) }
#[cfg(target_os = "linux")]
fn ui_servers() -> Vec<Srv> { processes(is_ui_cmdline) }

#[cfg(windows)]
fn split_cmdline(line: &str) -> Vec<String> {
    let mut out = vec![];
    let mut cur = String::new();
    let mut quoted = false;
    for c in line.chars() {
        if c == '"' { quoted = !quoted; }
        else if c.is_whitespace() && !quoted { if !cur.is_empty() { out.push(std::mem::take(&mut cur)); } }
        else { cur.push(c); }
    }
    if !cur.is_empty() { out.push(cur); }
    out
}

#[cfg(windows)]
fn windows_processes() -> Vec<Srv> {
    let mut out = vec![];
    let script = r#"Get-CimInstance Win32_Process -Filter "Name='pyroclast.exe'" | ForEach-Object { $_.ProcessId.ToString() + "`t" + $_.ExecutablePath + "`t" + $_.CommandLine }"#;
    let mut c = Command::new("powershell");
    pc::prepare(&mut c);
    if let Ok(o) = pc::output(c.args(["-NoProfile", "-NonInteractive", "-Command", script])) {
        for line in String::from_utf8_lossy(&o.stdout).lines() {
            let mut p = line.splitn(3, '\t');
            let (Some(pid), Some(_path), Some(cmd)) = (p.next(), p.next(), p.next()) else { continue };
            let Ok(pid) = pid.trim().parse::<u32>() else { continue };
            if pid == std::process::id() || !pc::is_us(pid) { continue; }
            out.push(Srv { pid, args: split_cmdline(cmd) });
        }
    }
    out
}

#[cfg(windows)]
fn servers() -> Vec<Srv> {
    let mut out: Vec<Srv> = windows_processes().into_iter().filter(|s| is_serve_cmdline(&s.args)).collect();
    if out.is_empty() {
        if let Some(s) = read_run_state() {
            if pc::is_us(s.pid) { out.push(Srv { pid: s.pid, args: s.args }); }
        }
    }
    out
}

#[cfg(windows)]
fn ui_servers() -> Vec<Srv> {
    let mut out: Vec<Srv> = windows_processes().into_iter().filter(|s| is_ui_cmdline(&s.args)).collect();
    if out.is_empty() {
        if let Some(s) = read_ui_state() {
            if pc::is_us(s.pid) { out.push(Srv { pid: s.pid, args: vec![String::new(), "ui".into(), "--port".into(), s.port.to_string()] }); }
        }
    }
    out
}

#[cfg(not(any(windows, target_os = "linux")))]
fn servers() -> Vec<Srv> {
    read_run_state().filter(|s| pc::is_us(s.pid)).map(|s| vec![Srv { pid: s.pid, args: s.args }]).unwrap_or_default()
}

#[cfg(not(any(windows, target_os = "linux")))]
fn ui_servers() -> Vec<Srv> {
    read_ui_state().filter(|s| pc::is_us(s.pid)).map(|s| vec![Srv { pid: s.pid, args: vec![String::new(), "ui".into(), "--port".into(), s.port.to_string()] }]).unwrap_or_default()
}

#[cfg(unix)]
extern "C" {
    fn kill(pid: i32, sig: i32) -> i32;
    fn setsid() -> i32;
}

#[cfg(unix)]
fn detach(cmd: &mut Command) {
    use std::os::unix::process::CommandExt;
    unsafe {
        cmd.pre_exec(|| { if setsid() < 0 { return Err(std::io::Error::last_os_error()); } Ok(()) });
    }
}

#[cfg(windows)]
fn detach(cmd: &mut Command) {
    use std::os::windows::process::CommandExt;
    // DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    cmd.creation_flags(0x0000_0008 | 0x0000_0200);
    keep_own_output();
}
/// A program that is started inherits every handle that allows it, also the pipe that our own output goes to. A server that stays would keep that pipe
/// open, and whoever reads what `pyroclast start` says would wait for its end forever. What `cmd` itself names as its output is not touched by this.
#[cfg(windows)]
fn keep_own_output() {
    use std::os::windows::io::{AsRawHandle, RawHandle};
    #[link(name = "kernel32")]
    extern "system" { fn SetHandleInformation(h: RawHandle, mask: u32, flags: u32) -> i32; }
    const INHERIT: u32 = 1;
    for h in [std::io::stdin().as_raw_handle(), std::io::stdout().as_raw_handle(), std::io::stderr().as_raw_handle()] {
        // without a console there is none, and a console's own handle may refuse: both are harmless
        if !h.is_null() { unsafe { SetHandleInformation(h, INHERIT, 0); } }
    }
}

#[cfg(not(any(unix, windows)))]
fn detach(_cmd: &mut Command) {}

fn say(name: &str, text: &str) {
    let line = format!("[{name}] {text}");
    println!("{line}");
    let logs = data_dir().join("logs");
    let _ = fs::create_dir_all(&logs);
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(logs.join("start.log")) { let _ = writeln!(f, "{line}"); }
}

fn port_in_use(host: &str, port: u16) -> bool {
    let Ok(addrs) = (host, port).to_socket_addrs() else { return false };
    addrs.into_iter().any(|a| TcpStream::connect_timeout(&a, Duration::from_secs(3)).is_ok())
}

fn http_get(host: &str, port: u16, path: &str) -> Option<(u16, String)> {
    let addr = (host, port).to_socket_addrs().ok()?.next()?;
    let mut s = TcpStream::connect_timeout(&addr, Duration::from_secs(3)).ok()?;
    let _ = s.set_read_timeout(Some(Duration::from_secs(3)));
    let _ = s.set_write_timeout(Some(Duration::from_secs(3)));
    s.write_all(format!("GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\n\r\n").as_bytes()).ok()?;
    let mut b = vec![];
    let _ = s.take(2 << 20).read_to_end(&mut b);
    let text = String::from_utf8_lossy(&b);
    let (head, body) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
    let code = head.lines().next().and_then(|l| l.split_whitespace().nth(1)).and_then(|x| x.parse::<u16>().ok()).unwrap_or(0);
    Some((code, body.to_string()))
}

fn health(host: &str, port: u16) -> Option<J> {
    let (code, body) = http_get(host, port, "/health")?;
    if code != 200 && code != 503 { return None; }
    let j = J::parse(body.trim()).ok()?;
    (j.get("engine").and_then(J::str) == Some("pyroclast")).then_some(j)
}

fn ui_port_of(args: &[String]) -> u16 {
    opt_value(args, "port").and_then(|v| parse_port(&v).ok()).unwrap_or(UI_PORT)
}

fn is_ui_open_response(body: &str) -> bool { body.trim_start().starts_with("{\"ui\":\"pyroclast\"") }

fn page_disabled() -> bool { std::env::var("PYROCLAST_PAGE").ok().as_deref() == Some("0") }

fn display_available() -> bool {
    #[cfg(windows)]
    { true }
    #[cfg(not(windows))]
    {
        std::env::var_os("DISPLAY").is_some_and(|v| !v.is_empty()) || std::env::var_os("WAYLAND_DISPLAY").is_some_and(|v| !v.is_empty())
    }
}

fn should_open_browser(page: Option<&str>, has_display: bool) -> bool { page != Some("0") && has_display }

fn open_page(name: &str, host: &str, port: u16, ui_on: bool, given: &[String]) {
    if ui_on {
        say(name, &format!("the page: http://{host}:{port}"));
        if !page_disabled() { let _ = pc::open(&format!("http://{host}:{port}")); }
        return;
    }
    if page_disabled() { return; }
    let Ok(exe) = std::env::current_exe() else { return };
    let mut c = Command::new(exe);
    c.args(["ui", "--aside", "on"]).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    if let Some(k) = extract_api_key(given).or_else(|| env_text("PYROCLAST_API_KEY")) { c.env("PYROCLAST_API_KEY", k); }
    detach(&mut c);
    if c.spawn().is_err() { say(name, "the page could not be started"); return; }
    #[cfg(not(windows))]
    if !display_available() {
        say(name, &format!("the page: http://127.0.0.1:{UI_PORT} (from another PC: ssh -L {UI_PORT}:127.0.0.1:{UI_PORT})"));
    }
}

/// `pyroclast` with no arguments: start the page in the background, open it and return to the terminal.
pub fn launch() -> Result<(), String> {
    let port = UI_PORT;
    let existing = ui_servers().first().map(|s| ui_port_of(&s.args)).or_else(|| {
        let (code, body) = http_get("127.0.0.1", port, "/api/open")?;
        (code == 200 && is_ui_open_response(&body)).then_some(port)
    });
    if let Some(port) = existing {
        let url = format!("http://127.0.0.1:{port}");
        println!("Pyroclast {} is already running: {url}", crate::VERSION);
        if should_open_browser(std::env::var("PYROCLAST_PAGE").ok().as_deref(), display_available()) { let _ = pc::open(&url); }
        return Ok(());
    }
    let data = data_dir();
    let logs = data.join("logs");
    fs::create_dir_all(&logs).map_err(|e| format!("{}: {e}", logs.display()))?;
    let log_path = logs.join("ui.log");
    let out = File::create(&log_path).map_err(|e| format!("{}: {e}", log_path.display()))?;
    let err = OpenOptions::new().create(true).append(true).open(&log_path).map_err(|e| format!("{}: {e}", log_path.display()))?;
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let browser = if page_disabled() { "off" } else { "on" };
    let mut cmd = Command::new(&exe);
    cmd.args(["ui", "--browser", browser]).stdin(Stdio::null()).stdout(Stdio::from(out)).stderr(Stdio::from(err));
    detach(&mut cmd);
    let mut child = cmd.spawn().map_err(|e| format!("Pyroclast could not be started: {e}"))?;
    write_ui_state(child.id(), "127.0.0.1", port)?;
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        if let Ok(Some(status)) = child.try_wait() {
            let code = status.code().map_or_else(|| "signal".to_string(), |c| c.to_string());
            let _ = fs::remove_file(ui_run_path());
            println!("Pyroclast exited during start (code {code}); see {}", log_path.display());
            tail(&log_path, 8, &[]);
            return Err(format!("Pyroclast exited during start (code {code})"));
        }
        if let Some((code, body)) = http_get("127.0.0.1", port, "/api/open") {
            if code == 200 && is_ui_open_response(&body) { break; }
        }
        if Instant::now() >= deadline {
            let _ = fs::remove_file(ui_run_path());
            println!("Pyroclast did not answer after 15 s; see {}", log_path.display());
            tail(&log_path, 8, &[]);
            return Err("Pyroclast was not ready after 15 s".into());
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    println!("Pyroclast {} started: http://127.0.0.1:{port}", crate::VERSION);
    println!("Stop: pyroclast stop   Status: pyroclast status   Restart: pyroclast restart");
    #[cfg(not(windows))]
    if !display_available() { println!("(from another PC: ssh -L {port}:127.0.0.1:{port})"); }
    Ok(())
}

fn tail(path: &Path, n: usize, given: &[String]) {
    let Ok(mut f) = File::open(path) else { return };
    let len = f.metadata().map_or(0, |m| m.len());
    let start = len.saturating_sub(64 << 10);
    let mut b = vec![];
    if f.seek(SeekFrom::Start(start)).is_err() || f.read_to_end(&mut b).is_err() { return }
    let text = String::from_utf8_lossy(&b);
    let lines: Vec<&str> = text.lines().collect();
    let key = extract_api_key(given);
    for line in &lines[lines.len().saturating_sub(n)..] {
        let line = key.as_deref().map_or_else(|| (*line).to_string(), |k| line.replace(k, "..."));
        println!("{line}");
    }
}

fn settings_and_start(name: &str, model: &str, given: &[String], again: bool) -> Result<(), String> {
    let data = data_dir();
    let (typed, key) = (given, extract_api_key(given));
    let given = &without_key(given)[..];
    let opts = settings_opts(&data, name, given);
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut line = vec![exe.to_string_lossy().into_owned(), "serve".into(), "--model".into(), model.to_string()];
    line.extend(opts.iter().cloned());
    line.extend(given.iter().cloned());
    let (host, port) = address_of(&line);
    let ui_on = ui_enabled(&line);
    if !again && servers().iter().any(|s| s.args == line) {
        open_page(name, &host, port, ui_on, typed);
        say(name, "already running");
        return Ok(());
    }
    stop_servers()?;
    if port_in_use(&host, port) { return Err(format!("port {port} is used by another program")); }
    let logs = data.join("logs");
    fs::create_dir_all(&logs).map_err(|e| format!("{}: {e}", logs.display()))?;
    for f in ["server", "engine"] {
        let from = logs.join(format!("{f}.log"));
        if from.exists() {
            let to = logs.join(format!("{f}.prev.log"));
            let _ = fs::remove_file(&to);
            let _ = fs::rename(&from, &to);
        }
    }
    let out = File::create(logs.join("server.log")).map_err(|e| format!("{}: {e}", logs.join("server.log").display()))?;
    let err = File::create(logs.join("engine.log")).map_err(|e| format!("{}: {e}", logs.join("engine.log").display()))?;
    let mut shown_args = opts.clone();
    shown_args.extend(typed.iter().cloned());
    say(name, &format!("starting Pyroclast ({model}) on http://{host}:{port}/v1{}", if shown_args.is_empty() { String::new() } else { format!(", options: {}", shown(&shown_args)) }));
    let mut cmd = Command::new(&exe);
    cmd.args(["serve", "--model", model]).args(&opts).args(given);
    if let Some(k) = &key { cmd.env("PYROCLAST_API_KEY", k); }
    cmd.stdin(Stdio::null()).stdout(Stdio::from(out)).stderr(Stdio::from(err));
    detach(&mut cmd);
    let mut child = cmd.spawn().map_err(|e| format!("Pyroclast could not be started: {e}"))?;
    let pid = child.id();
    let state = RunState { pid, name: Some(name.to_string()), model: Some(model.to_string()), host: host.clone(), port, args: redact(typed) };
    write_run_state(&state)?;
    open_page(name, &host, port, ui_on, typed);
    for i in 1..=300 {
        std::thread::sleep(Duration::from_secs(1));
        if let Ok(Some(status)) = child.try_wait() {
            let code = status.code().map_or_else(|| "signal".to_string(), |c| c.to_string());
            say(name, &format!("exited during start (code {code}); see {}", logs.join("engine.log").display()));
            tail(&logs.join("engine.log"), 8, typed);
            return Err(format!("Pyroclast exited during start (code {code})"));
        }
        if let Some(h) = health(&host, port) {
            if h.get("status").and_then(J::str) == Some("ok") {
                let ctx = h.get("max_ctx").and_then(J::num).map_or(String::new(), |n| format!(", context {}", n as u64));
                let experts = h.get("total_experts").and_then(J::num).filter(|n| *n > 0.0)
                    .and_then(|t| h.get("vram_experts").and_then(J::num).map(|v| format!(", {} of {} experts in VRAM", v as u64, t as u64)))
                    .unwrap_or_default();
                say(name, &format!("ready after {i} s (Pyroclast{ctx}{experts})"));
                return Ok(());
            }
        }
    }
    say(name, "not ready after 5 min");
    Err("Pyroclast was not ready after 5 min".into())
}

/// `pyroclast start [NAME] [--model MODEL] [engine options...]`
pub fn start(args: &[String]) -> Result<(), String> {
    let p = parse_start_args(args)?;
    let model = p.model.clone().or_else(|| p.name.clone()).unwrap_or_else(|| "nemochonk".into());
    let name = p.name.clone().unwrap_or_else(|| model.clone());
    settings_and_start(&name, &model, &p.given, false)
}

#[cfg(target_os = "linux")]
fn pid_has_command(pid: u32, cmd: &str) -> bool {
    fs::read(format!("/proc/{pid}/cmdline")).ok().is_some_and(|raw| {
        let args: Vec<&[u8]> = raw.split(|b| *b == 0).filter(|b| !b.is_empty()).collect();
        args.get(1).is_some_and(|a| *a == cmd.as_bytes())
    })
}

#[cfg(target_os = "linux")]
fn pid_is_serve(pid: u32) -> bool { pid_has_command(pid, "serve") }
#[cfg(target_os = "linux")]
fn pid_is_ui(pid: u32) -> bool { pid_has_command(pid, "ui") }

#[cfg(not(target_os = "linux"))]
fn pid_is_serve(_pid: u32) -> bool { true }
#[cfg(not(target_os = "linux"))]
fn pid_is_ui(_pid: u32) -> bool { true }

fn stop_pids(pids: &BTreeSet<u32>) -> Result<(), String> {
    if pids.is_empty() { return Ok(()); }
    #[cfg(not(windows))]
    {
        for &pid in pids { unsafe { kill(pid as i32, 15); } }
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(30) {
            if pids.iter().all(|&p| pc::over(p)) { return Ok(()); }
            std::thread::sleep(Duration::from_millis(250));
        }
        for &pid in pids { if !pc::over(pid) { unsafe { kill(pid as i32, 9); } } }
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(15) {
            if pids.iter().all(|&p| pc::over(p)) { return Ok(()); }
            std::thread::sleep(Duration::from_millis(200));
        }
        Err("the running Pyroclast process does not end".into())
    }
    #[cfg(windows)]
    {
        for &pid in pids {
            if pc::over(pid) { continue; }
            // a model ends with its page: then it is on its way out already and cannot be ended once more, only waited for
            if let Err(e) = pc::end(pid) {
                let start = Instant::now();
                while !pc::over(pid) { if start.elapsed() > Duration::from_secs(30) { return Err(e); } std::thread::sleep(Duration::from_millis(100)); }
            }
        }
        Ok(())
    }
}

fn stop_servers() -> Result<(), String> {
    let mut ui_pids: BTreeSet<u32> = ui_servers().into_iter().map(|s| s.pid).collect();
    if let Some(st) = read_ui_state() {
        if pc::is_us(st.pid) && pid_is_ui(st.pid) { ui_pids.insert(st.pid); }
    }
    // Stop the page first so its keeper cannot restart or fight the engine while it goes.
    stop_pids(&ui_pids)?;
    let mut serve_pids: BTreeSet<u32> = servers().into_iter().map(|s| s.pid).collect();
    if let Some(st) = read_run_state() {
        if pc::is_us(st.pid) && pid_is_serve(st.pid) { serve_pids.insert(st.pid); }
    }
    stop_pids(&serve_pids)?;
    let _ = fs::remove_file(run_path());
    let _ = fs::remove_file(ui_run_path());
    Ok(())
}

/// `pyroclast stop`
pub fn stop(_args: &[String]) -> Result<(), String> { stop_servers() }

/// `pyroclast status`
pub fn status(_args: &[String]) -> Result<(), String> {
    println!("Pyroclast {}", crate::VERSION);
    println!("home: {}", data_dir().display());
    match runtime_path() {
        Some(p) => println!("HIP runtime: {}", p.display()),
        None => println!("HIP runtime: not found"),
    }
    let uis = ui_servers();
    let runs = servers();
    if uis.is_empty() && runs.is_empty() {
        println!("nothing is running");
        return Ok(());
    }
    let saved = read_ui_state();
    for u in uis {
        let mine = saved.as_ref().filter(|s| s.pid == u.pid);
        let host = mine.map_or("127.0.0.1", |s| s.host.as_str());
        let port = mine.map_or_else(|| ui_port_of(&u.args), |s| s.port);
        let ok = http_get(host, port, "/api/open").is_some_and(|(code, body)| code == 200 && is_ui_open_response(&body));
        println!("ui: http://{host}:{port} ({})", if ok { "ok" } else { "does not answer" });
    }
    for s in runs {
        let (host, port) = address_of(&s.args);
        let model = opt_value(&s.args, "model").unwrap_or_else(|| "nemochonk".into());
        let st = health(&host, port).and_then(|h| h.get("status").and_then(J::str).map(str::to_string)).unwrap_or_else(|| "does not answer".into());
        println!("running: {model} on http://{host}:{port}/v1 ({st})");
    }
    Ok(())
}

fn runtime_path() -> Option<PathBuf> {
    if let Some(d) = crate::hip::rocm_dir().filter(|d| d.is_dir()) { return Some(d); }
    pc::other_runtime()
}

fn command_options(args: &[String]) -> Vec<String> {
    let mut out = vec![];
    let mut i = 0;
    let mut started = false;
    let mut skip = false;
    while i < args.len() {
        let a = &args[i];
        if !started { if a == "serve" { started = true; } i += 1; continue; }
        if skip { skip = false; i += 1; continue; }
        if a == "--model" || a == "-m" { skip = true; i += 1; continue; }
        if a.starts_with("--model=") { i += 1; continue; }
        out.push(a.clone());
        i += 1;
    }
    out
}

/// `pyroclast restart [NAME] [--model MODEL] [options]`
pub fn restart(args: &[String]) -> Result<(), String> {
    if args.is_empty() && !run_path().exists() && servers().is_empty() && (!ui_servers().is_empty() || ui_run_path().exists()) {
        stop_servers()?;
        return launch();
    }
    let p = parse_start_args(args)?;
    let old = read_run_state();
    let mut name = p.name.clone().or_else(|| old.as_ref().and_then(|o| o.name.clone()));
    let model = match (&p.model, &p.name, &old) {
        (Some(m), _, _) => m.clone(),
        (None, Some(n), Some(o)) if o.name.as_deref() == Some(n.as_str()) => o.model.clone().unwrap_or_else(|| n.clone()),
        (None, Some(n), _) => n.clone(),
        (None, None, Some(o)) => o.model.clone().unwrap_or_else(|| "nemochonk".into()),
        (None, None, None) => "nemochonk".into(),
    };
    if name.is_none() { name = Some(model.clone()); }
    let mut given = options_again(&p.given, old.as_ref().map_or(&[], |o| &o.args));
    // If there is no run/server.json (for example a server started by the page), recover from its command line.
    if old.is_none() && p.model.is_none() && p.name.is_none() && p.given.is_empty() {
        if let Some(s) = servers().into_iter().next() {
            if let Some(m) = opt_value(&s.args, "model") {
                given = clean_restart_args(&command_options(&s.args));
                let port = opt_value(&s.args, "port").and_then(|p| p.split(',').next()?.trim().parse().ok()).unwrap_or(8083);
                keeps_its_key(&given, http_get("127.0.0.1", port, "/v1/models").is_some_and(|a| a.0 == 401))?;
                return settings_and_start(&m, &m, &given, true);
            }
        }
    }
    keeps_its_key(&given, old.as_ref().is_some_and(|o| had_key(&o.args)))?;
    settings_and_start(name.as_deref().unwrap_or(&model), &model, &given, true)
}

// ---------------------------------------------------------------- update

fn container() -> bool { Path::new("/.dockerenv").exists() || Path::new("/run/.containerenv").exists() }

fn source_checkout() -> bool {
    std::env::current_exe().ok().is_some_and(|exe| {
        exe.ancestors().skip(1).take(8).any(|d| d.join("Cargo.toml").is_file() && d.join("src").join("main.rs").is_file())
    })
}

fn managed() -> bool {
    if container() || source_checkout() { return false; }
    let Ok(exe) = std::env::current_exe() else { return false };
    let canon = |p: &Path| fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    canon(&exe).starts_with(canon(&install_home()))
}

fn print_update_instructions() {
    println!("This Pyroclast installation is not managed by the native installer, so `pyroclast update` will not replace its binary.");
    if container() {
        println!("It seems to run in a Docker container: update the image or rebuild it, for example `docker compose pull && docker compose up -d`, or build with `docker compose build`.");
    } else if source_checkout() {
        println!("This is a source checkout: update the repository and build again with `git pull && cargo build --release`.");
    } else {
        println!("It was installed by your package manager or by hand: update it with your package manager (for example `sudo pacman -Syu pyroclast` or `sudo apt update && sudo apt install --only-upgrade pyroclast`), or reinstall it with install.sh / install.ps1 from the release page.");
        println!("Manual binary installs live on https://github.com/{}/releases", default_repo());
    }
}

fn with_v(s: &str) -> String {
    let s = s.trim();
    if s.starts_with('v') { s.to_string() } else { format!("v{s}") }
}

fn version_of(s: &str) -> String { s.trim().trim_start_matches('v').to_string() }

fn version_parts(v: &str) -> Vec<u64> {
    version_of(v).split(|c: char| !c.is_ascii_digit()).filter(|s| !s.is_empty()).filter_map(|s| s.parse().ok()).collect()
}

/// Compares dotted version numbers, ignoring a leading v and missing trailing zeroes.
pub(crate) fn version_cmp(a: &str, b: &str) -> std::cmp::Ordering {
    let (pa, pb) = (version_parts(a), version_parts(b));
    for i in 0..pa.len().max(pb.len()) {
        let x = pa.get(i).copied().unwrap_or(0);
        let y = pb.get(i).copied().unwrap_or(0);
        if x != y { return x.cmp(&y); }
    }
    std::cmp::Ordering::Equal
}

/// How this Pyroclast gets a new version. `Button`: by itself, because the installer put it there.
#[derive(Debug, PartialEq)]
pub(crate) enum Way { Button, Command(&'static str), Words(&'static str) }
pub(crate) fn way() -> Way {
    if managed() { Way::Button }
    else if container() { Way::Command("docker compose pull; docker compose up -d") }
    else if source_checkout() { Way::Command("git pull; cargo build --release") }
    else { Way::Words("It was installed by a package manager or by hand, so it is updated there.") }
}
/// Where the list of releases comes from. PYROCLAST_FEED, a folder of one's own with releases, has it as releases.json.
pub(crate) fn releases_url() -> String {
    env_text("PYROCLAST_FEED").map_or_else(|| format!("https://api.github.com/repos/{}/releases?per_page=20", default_repo()), |f| format!("{}/releases.json", f.trim_end_matches('/')))
}

fn github_latest_tag() -> Result<String, String> {
    let repo = default_repo();
    let url = format!("https://api.github.com/repos/{repo}/releases/latest");
    let text = crate::ui::fetch::text(&url).map_err(|e| format!("could not check releases at {url}: {e}"))?;
    let j = J::parse(&text).map_err(|e| format!("invalid answer from {url}: {e}"))?;
    j.get("tag_name").and_then(J::str).map(with_v).ok_or_else(|| format!("no tag_name in answer from {url}"))
}

fn loopback_http(url: &str) -> bool {
    url.starts_with("http://127.0.0.1:") || url.starts_with("http://localhost:") || url.starts_with("http://[::1]:")
}

fn safe_url(url: &str) -> bool { url.starts_with("https://") || loopback_http(url) }

fn ensure_safe_url(url: &str, what: &str) -> Result<(), String> {
    if safe_url(url) { Ok(()) } else { Err(format!("{what} {url}: only https:// addresses are allowed (or http://127.0.0.1 for a local test)")) }
}

/// Archive and asset names must be ordinary file names: no separators, traversal, whitespace or option-like characters.
fn valid_filename(name: &str) -> bool {
    if name.is_empty() || name.len() > 255 || name.starts_with('.') || name.starts_with('-') || name.contains("..") { return false; }
    if name.contains('/') || name.contains('\\') || name.chars().any(|c| c.is_whitespace() || c.is_control()) { return false; }
    name.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_' | '+'))
}

fn valid_sha(s: &str) -> bool { s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()) }

/// Parses SHA256SUMS.txt into (filename, lowercase sha256). Malformed or unsafe lines are ignored.
fn parse_sha256sums(text: &str) -> Vec<(String, String)> {
    let mut out = vec![];
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') { continue; }
        let mut parts = line.split_whitespace();
        let (Some(sha), Some(name)) = (parts.next(), parts.next()) else { continue };
        if parts.next().is_some() || !valid_sha(sha) { continue; }
        let name = name.strip_prefix('*').unwrap_or(name);
        if !valid_filename(name) { continue; }
        out.push((name.to_string(), sha.to_ascii_lowercase()));
    }
    out
}

fn sha_for(sums: &[(String, String)], name: &str) -> Option<String> {
    if !valid_filename(name) { return None; }
    sums.iter().find(|(n, _)| n == name).map(|(_, sha)| sha.clone())
}

/// Rejects absolute paths, parent traversal and other names that could leave the extraction folder.
fn safe_archive_path(p: &str) -> bool {
    if p.is_empty() || p.starts_with('/') || p.contains('\\') || p.contains('\0') { return false; }
    let rest = p.trim_start_matches("./");
    if rest.is_empty() { return true; }
    if rest.len() >= 2 && rest.as_bytes()[0].is_ascii_alphabetic() && rest.as_bytes()[1] == b':' { return false; }
    !rest.split('/').any(|c| c == ".." || c.is_empty() && !p.ends_with('/'))
}

/// Lists a tar.gz archive and rejects absolute paths and traversal before extracting it into `dest`.
fn safe_extract_tar_gz(archive: &Path, dest: &Path) -> Result<(), String> {
    let list = pc::output(Command::new("tar").arg("-tzf").arg(archive)).map_err(|e| format!("tar could not be started: {e}"))?;
    if !list.status.success() {
        return Err(format!("tar could not read {}: {}", archive.display(), String::from_utf8_lossy(&list.stderr).trim()));
    }
    let text = String::from_utf8(list.stdout).map_err(|_| format!("{} contains non-UTF-8 file names", archive.display()))?;
    let mut entries = 0;
    for line in text.lines() {
        let p = line.trim_end_matches('\r');
        if !safe_archive_path(p) { return Err(format!("archive {} contains an unsafe path: {p}", archive.display())); }
        entries += 1;
    }
    if entries == 0 { return Err(format!("archive {} is empty", archive.display())); }
    fs::create_dir_all(dest).map_err(|e| format!("{}: {e}", dest.display()))?;
    let ex = pc::output(Command::new("tar").arg("-xzf").arg(archive).arg("-C").arg(dest)).map_err(|e| format!("tar could not be started: {e}"))?;
    if !ex.status.success() {
        return Err(format!("tar could not extract {}: {}", archive.display(), String::from_utf8_lossy(&ex.stderr).trim()));
    }
    Ok(())
}

#[cfg(windows)]
fn safe_extract_zip(archive: &Path, dest: &Path) -> Result<(), String> {
    let ps = |script: &str| {
        let mut c = Command::new("powershell");
        pc::prepare(&mut c);
        pc::output(c.args(["-NoProfile", "-NonInteractive", "-Command", script]).env("PYROCLAST_ZIP", archive).env("PYROCLAST_DEST", dest)).map_err(|e| format!("powershell could not be started: {e}"))
    };
    let list = ps("Add-Type -AssemblyName System.IO.Compression.FileSystem; $z=[IO.Compression.ZipFile]::OpenRead($env:PYROCLAST_ZIP); try { $z.Entries | ForEach-Object { $_.FullName } } finally { $z.Dispose() }")?;
    if !list.status.success() { return Err(format!("the zip archive could not be read: {}", String::from_utf8_lossy(&list.stderr).trim())); }
    let text = String::from_utf8(list.stdout).map_err(|_| format!("{} contains non-UTF-8 file names", archive.display()))?;
    let mut entries = 0;
    for line in text.lines() {
        let p = line.trim_end_matches('\r');
        if !safe_archive_path(p) { return Err(format!("archive {} contains an unsafe path: {p}", archive.display())); }
        entries += 1;
    }
    if entries == 0 { return Err(format!("archive {} is empty", archive.display())); }
    fs::create_dir_all(dest).map_err(|e| format!("{}: {e}", dest.display()))?;
    let ex = ps("Expand-Archive -LiteralPath $env:PYROCLAST_ZIP -DestinationPath $env:PYROCLAST_DEST -Force")?;
    if !ex.status.success() { return Err(format!("the zip archive could not be extracted: {}", String::from_utf8_lossy(&ex.stderr).trim())); }
    Ok(())
}

#[cfg(not(windows))]
fn safe_extract_zip(_archive: &Path, _dest: &Path) -> Result<(), String> { Err("zip archives are only used on Windows".into()) }

fn find_binary(dir: &Path, bin_name: &str) -> Option<PathBuf> {
    let direct = dir.join(bin_name);
    if direct.is_file() { return Some(direct); }
    fn walk(dir: &Path, bin_name: &str, depth: usize) -> Option<PathBuf> {
        if depth == 0 { return None; }
        let mut entries: Vec<_> = fs::read_dir(dir).ok()?.flatten().map(|e| e.path()).collect();
        entries.sort();
        for p in &entries { if p.file_name().is_some_and(|n| n == bin_name) && p.is_file() { return Some(p.clone()); } }
        for p in &entries { if p.is_dir() { if let Some(found) = walk(p, bin_name, depth - 1) { return Some(found); } } }
        None
    }
    walk(dir, bin_name, 4)
}

fn check_sha256(path: &Path, name: &str, expected: &str) -> Result<(), String> {
    let expected = expected.trim().to_ascii_lowercase();
    if !valid_sha(&expected) { return Err(format!("invalid SHA-256 for {name}: '{expected}'")); }
    let got = crate::ui::fetch::sha256_file(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if !got.eq_ignore_ascii_case(&expected) {
        let _ = fs::remove_file(path);
        return Err(format!("SHA-256 mismatch for {name}: expected {expected}, got {got}; the download was deleted"));
    }
    Ok(())
}

/// Downloads `url` to `dest` and verifies its SHA-256; a file with another checksum is deleted and refused.
fn download_checked(url: &str, dest: &Path, expected: &str) -> Result<(), String> {
    let name = dest.file_name().and_then(|n| n.to_str()).ok_or_else(|| format!("{}: not a file name", dest.display()))?;
    if !valid_filename(name) { return Err(format!("refusing unsafe archive name '{name}'")); }
    let expected = expected.trim().to_ascii_lowercase();
    if !valid_sha(&expected) { return Err(format!("invalid SHA-256 for {name}: '{expected}'")); }
    if let Some(par) = dest.parent() { fs::create_dir_all(par).map_err(|e| format!("{}: {e}", par.display()))?; }
    let _ = fs::remove_file(dest);
    eprintln!("Downloading {name} ...");
    if let Err(e) = crate::ui::fetch::download_to(url, dest, 1800) {
        let _ = fs::remove_file(dest);
        return Err(format!("downloading {name} failed: {e}"));
    }
    check_sha256(dest, name, &expected)
}

/// Where the version before lies.
fn previous(target: &Path) -> PathBuf { target.with_file_name(format!("{}.old", target.file_name().unwrap_or_default().to_string_lossy())) }
/// Puts `staged` in the place of `target`. The version before stays beside it as `.old`.
fn install_atomic(staged: &Path, target: &Path) -> Result<(), String> {
    let dir = target.parent().ok_or_else(|| format!("{}: no folder", target.display()))?;
    fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let name = target.file_name().unwrap_or_default().to_string_lossy().into_owned();
    let tmp = dir.join(format!(".{name}.new"));
    let _ = fs::remove_file(&tmp);
    fs::copy(staged, &tmp).map_err(|e| format!("{}: {e}", tmp.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&tmp, fs::Permissions::from_mode(0o755)).map_err(|e| format!("{}: {e}", tmp.display()))?;
    }
    #[cfg(windows)]
    {
        // one that still runs, such as the one this program was started anew from, can be renamed but not deleted
        for e in fs::read_dir(dir).into_iter().flatten().flatten() { if e.file_name().to_string_lossy().starts_with(&format!("{name}.old-")) { let _ = fs::remove_file(e.path()); } }
        let old = previous(target);
        if old.exists() && fs::remove_file(&old).is_err() {
            fs::rename(&old, dir.join(format!("{name}.old-{}", std::process::id()))).map_err(|e| format!("{}: {e}", old.display()))?;
        }
        if target.exists() { fs::rename(target, &old).map_err(|e| format!("{}: {e}", target.display()))?; }
        if let Err(e) = fs::rename(&tmp, target) {
            let _ = fs::rename(&old, target);
            return Err(format!("{}: {e}", target.display()));
        }
        return Ok(());
    }
    #[cfg(not(windows))]
    {
        if target.exists() { fs::copy(target, previous(target)).map_err(|e| format!("{}: {e}", target.display()))?; }
        fs::rename(&tmp, target).map_err(|e| format!("{}: {e}", target.display()))?;
        Ok(())
    }
}

#[cfg(unix)]
fn ensure_bin_link(target: &Path, bin_name: &str) -> Result<(), String> {
    use std::os::unix::fs::symlink;
    let bdir = bin_dir();
    let link = bdir.join(bin_name);
    let target = std::path::absolute(target).unwrap_or_else(|_| target.to_path_buf());
    if link == target { return Ok(()); }
    if link.is_symlink() && fs::canonicalize(&target).is_ok() && fs::canonicalize(&link).ok() == fs::canonicalize(&target).ok() { return Ok(()); }
    fs::create_dir_all(&bdir).map_err(|e| format!("{}: {e}", bdir.display()))?;
    if link.is_symlink() { fs::remove_file(&link).map_err(|e| format!("{}: {e}", link.display()))?; }
    if !link.exists() {
        symlink(&target, &link).map_err(|e| format!("{}: {e}", link.display()))?;
    } else if fs::canonicalize(&link).ok() != fs::canonicalize(&target).ok() {
        eprintln!("warning: {} exists and is not a symlink to {}; it was left unchanged", link.display(), target.display());
    }
    Ok(())
}

#[cfg(not(unix))]
fn ensure_bin_link(_target: &Path, _bin_name: &str) -> Result<(), String> { Ok(()) }

fn is_wanted(got: Option<&str>, want: Option<&str>) -> Result<(), String> {
    match want {
        Some(w) if got.is_none_or(|g| version_cmp(g, w).is_ne()) => Err(format!("the download says it is version {}, not {}; nothing was changed", got.unwrap_or("unknown"), version_of(w))),
        _ => Ok(()),
    }
}

fn parse_version_output(out: &str) -> Option<String> {
    let mut words = out.split_whitespace();
    match words.next() {
        Some("pyroclast") => words.next().map(str::to_string),
        _ => None,
    }
}

#[cfg(target_os = "linux")]
fn has_hip_library(dir: &Path) -> bool {
    fs::read_dir(dir.join("lib")).ok().is_some_and(|rd| rd.flatten().any(|e| e.file_name().to_string_lossy().starts_with("libamdhip64.so")))
}

#[cfg(target_os = "linux")]
fn update_rocm(work: &Path, home: &Path, feed: &str, sha: &str) -> Result<(), String> {
    let asset = "hip-runtime-linux-x64.tar.gz";
    let archive = work.join(asset);
    let url = format!("{feed}/{asset}");
    download_checked(&url, &archive, sha)?;
    let stage = work.join("rocm-stage");
    let _ = fs::remove_dir_all(&stage);
    fs::create_dir_all(&stage).map_err(|e| format!("{}: {e}", stage.display()))?;
    safe_extract_tar_gz(&archive, &stage)?;
    let staged = if has_hip_library(&stage) {
        stage.clone()
    } else if has_hip_library(&stage.join("rocm")) {
        stage.join("rocm")
    } else {
        return Err(format!("{asset} does not contain lib/libamdhip64.so*"));
    };
    let dest = home.join("rocm");
    let old = work.join("rocm-old");
    let _ = fs::remove_dir_all(&old);
    if dest.exists() { fs::rename(&dest, &old).map_err(|e| format!("{}: {e}", dest.display()))?; }
    if let Err(e) = fs::rename(&staged, &dest) {
        let _ = fs::rename(&old, &dest);
        return Err(format!("{}: {e}", dest.display()));
    }
    let _ = fs::remove_dir_all(&old);
    Ok(())
}

/// `want`: the version that was announced; another one is not installed.
fn install_update(work: &Path, home: &Path, feed: &str, asset: &str, sha: &str, sums: &[(String, String)], want: Option<&str>) -> Result<Option<String>, String> {
    #[cfg(not(target_os = "linux"))]
    let _ = sums; // only Linux gets the HIP runtime from the release
    let archive = work.join(asset);
    let url = format!("{feed}/{asset}");
    download_checked(&url, &archive, sha)?;
    let stage = work.join("stage");
    fs::create_dir_all(&stage).map_err(|e| format!("{}: {e}", stage.display()))?;
    if cfg!(windows) { safe_extract_zip(&archive, &stage)?; } else { safe_extract_tar_gz(&archive, &stage)?; }
    let bin_name = if cfg!(windows) { "pyroclast.exe" } else { "pyroclast" };
    let staged = find_binary(&stage, bin_name).ok_or_else(|| format!("{asset} does not contain a {bin_name} executable"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&staged, fs::Permissions::from_mode(0o755)).map_err(|e| format!("{}: {e}", staged.display()))?;
    }
    let new_version = version_in(&staged)?;
    is_wanted(new_version.as_deref(), want)?;
    let target = home.join(bin_name);
    install_atomic(&staged, &target)?;
    let extras: &[&str] = if cfg!(windows) { &["open-pyroclast.bat", "LICENSE"] } else { &["LICENSE"] };
    for extra in extras {
        let from = stage.join(extra);
        if from.is_file() { let _ = fs::copy(&from, home.join(extra)); }
    }
    ensure_bin_link(&target, bin_name)?;
    #[cfg(target_os = "linux")]
    {
        if home.join("rocm").is_dir() {
            if let Some(hsha) = sha_for(sums, "hip-runtime-linux-x64.tar.gz") {
                update_rocm(work, home, feed, &hsha)?;
            }
        }
    }
    Ok(new_version)
}

/// Downloads a release and puts it in the place of this one. `tag`: what it has to be, if that is known.
fn install_from(feed: &str, sums: &[(String, String)], tag: Option<&str>) -> Result<Option<String>, String> {
    let sha = sha_for(sums, ASSET).ok_or_else(|| format!("{ASSET} was not listed in {feed}/SHA256SUMS.txt"))?;
    let (home, work) = (install_home(), work_dir());
    let _ = fs::remove_dir_all(&work);
    fs::create_dir_all(&work).map_err(|e| format!("{}: {e}", work.display()))?;
    let result = install_update(&work, &home, feed, ASSET, &sha, sums, tag);
    let _ = fs::remove_dir_all(&work);
    result
}
fn work_dir() -> PathBuf { install_home().join(".tmp").join(format!("update-{}", std::process::id())) }
fn sums_of(feed: &str) -> Result<Vec<(String, String)>, String> {
    let url = format!("{feed}/SHA256SUMS.txt");
    crate::ui::fetch::text(&url).map(|t| parse_sha256sums(&t)).map_err(|e| format!("could not read {url}: {e}"))
}

// ---------------------------------------------------------------- for the page
/// Installs this version. The program that runs stays as it is until `again`.
pub(crate) fn install_release(version: &str) -> Result<(), String> {
    if !managed() { return Err("This Pyroclast cannot replace itself.".into()); }
    let feed = feed_url_for(version);
    ensure_safe_url(&feed, "PYROCLAST_FEED")?;
    install_from(&feed, &sums_of(&feed)?, Some(version)).map(|_| ())
}
/// Bytes of the download that are there.
pub(crate) fn arrived() -> u64 { fs::metadata(work_dir().join(ASSET)).map_or(0, |m| m.len()) }
pub(crate) fn has_previous() -> bool { previous(&install_home().join(PROGRAM)).is_file() }
/// Back to the version before the last update, which then counts as the one before.
pub(crate) fn install_previous(version: &str) -> Result<(), String> {
    if !managed() { return Err("This Pyroclast cannot replace itself.".into()); }
    let (target, work) = (install_home().join(PROGRAM), work_dir());
    fs::create_dir_all(&work).map_err(|e| format!("{}: {e}", work.display()))?;
    let staged = work.join(PROGRAM);
    let done = fs::copy(previous(&target), &staged).map_err(|e| format!("{}: {e}", previous(&target).display()))
        .and_then(|_| is_wanted(version_in(&staged)?.as_deref(), Some(version))).and_then(|_| install_atomic(&staged, &target));
    let _ = fs::remove_dir_all(&work);
    done
}
/// What a program says its version is.
fn version_in(program: &Path) -> Result<Option<String>, String> {
    let mut c = Command::new(program);
    pc::prepare(&mut c);
    let said = pc::output(c.arg("--version")).map_err(|e| format!("the new {} could not be run: {e}", program.display()))?;
    if !said.status.success() { return Err(format!("the new program failed its --version check: {}", String::from_utf8_lossy(&said.stderr).trim())); }
    Ok(parse_version_output(&String::from_utf8_lossy(&said.stdout)))
}
/// For the page that is started anew: the model it is to start again, or nothing.
pub(crate) const RESUME: &str = "PYROCLAST_RESUME";
/// The same command line, without a second window of the browser.
fn again_args(args: impl Iterator<Item = String>) -> Vec<String> {
    let (mut out, mut skip) = (vec![], false);
    for a in args {
        if std::mem::take(&mut skip) || a.starts_with("--browser=") { continue; }
        if a == "--browser" { skip = true; continue; }
        out.push(a);
    }
    if out.is_empty() { out.push("ui".into()); }
    out.extend(["--browser".into(), "off".into()]);
    out
}
/// Goes on as the program that lies there now. Comes back only if that did not work.
pub(crate) fn again(model: &str) -> Result<(), String> {
    let exe = install_home().join(PROGRAM);
    let mut c = Command::new(&exe);
    c.args(again_args(std::env::args().skip(1))).env(RESUME, model);
    let wrong = |e: std::io::Error| format!("{} could not be started: {e}", exe.display());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        Err(wrong(c.exec())) // the same process, so a terminal or a service notices nothing
    }
    #[cfg(not(unix))]
    {
        // in a window of its own this program stays until the new one ends, or the window would close
        if pc::has_window() { let s = c.status().map_err(wrong)?; std::process::exit(s.code().unwrap_or(1)); }
        detach(&mut c);
        let child = c.stdin(Stdio::null()).spawn().map_err(wrong)?;
        if let Some(s) = read_ui_state().filter(|s| s.pid == std::process::id()) { let _ = write_ui_state(child.id(), &s.host, s.port); }
        std::process::exit(0);
    }
}

/// `pyroclast update [--check] [--version TAG]`
pub fn update(args: &[String]) -> Result<(), String> {
    let usage = "usage: pyroclast update [--check] [--version TAG]";
    let mut check = false;
    let mut version_arg: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        match a.as_str() {
            "--check" => check = true,
            "--version" => {
                let v = args.get(i + 1).cloned().filter(|v| !v.trim().is_empty()).ok_or_else(|| "--version needs a value".to_string())?;
                version_arg = Some(v);
                i += 1;
            }
            _ if a.starts_with("--version=") => {
                let v = &a["--version=".len()..];
                if v.trim().is_empty() { return Err("--version needs a value".into()); }
                version_arg = Some(v.to_string());
            }
            _ => return Err(format!("update: unknown option '{a}'\n{usage}")),
        }
        i += 1;
    }
    if !managed() { print_update_instructions(); return Ok(()); }
    let env_feed = env_text("PYROCLAST_FEED").map(|f| f.trim_end_matches('/').to_string());
    let explicit_version = version_arg.or_else(|| env_text("PYROCLAST_VERSION"));
    let current = version_of(crate::VERSION);
    let mut fetched: Option<Vec<(String, String)>> = None;
    let (tag, feed) = if let Some(feed) = env_feed.clone() {
        ensure_safe_url(&feed, "PYROCLAST_FEED")?;
        fetched = Some(sums_of(&feed)?);
        (explicit_version.as_ref().map(|v| with_v(v)), feed)
    } else if let Some(v) = &explicit_version {
        let tag = with_v(v);
        let feed = feed_url_for(&tag);
        (Some(tag), feed)
    } else {
        let tag = github_latest_tag()?;
        let feed = release_feed(&tag);
        (Some(tag), feed)
    };
    if check {
        println!("installed: {current}");
        match &tag {
            Some(tag) => {
                let target = version_of(tag);
                println!("available: {target}");
                match version_cmp(&current, &target) {
                    std::cmp::Ordering::Less => println!("Update available: {current} -> {target}"),
                    std::cmp::Ordering::Equal => println!("Already up to date ({current})."),
                    std::cmp::Ordering::Greater => println!("Installed version ({current}) is newer than {target}."),
                }
            }
            None => println!("available: unknown (custom feed)"),
        }
        return Ok(());
    }
    if let Some(tag) = &tag {
        if version_cmp(&current, &version_of(tag)) != std::cmp::Ordering::Less && explicit_version.is_none() && env_feed.is_none() {
            println!("Already up to date ({current}{}).", if version_cmp(&current, &version_of(tag)).is_gt() { format!(", newer than {tag}") } else { String::new() });
            return Ok(());
        }
    }
    let sums = match fetched {
        Some(s) => s,
        None => sums_of(&feed)?,
    };
    let new_version = install_from(&feed, &sums, tag.as_deref())?;
    let shown_tag = tag.unwrap_or_else(|| with_v(new_version.as_deref().unwrap_or(crate::VERSION)));
    println!("Updated Pyroclast to {shown_tag}.");
    if !servers().is_empty() || !ui_servers().is_empty() { println!("Run: pyroclast restart"); }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &[&str]) -> Vec<String> { v.iter().map(|x| x.to_string()).collect() }
    fn temp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("pyroclast-manage-{}-{tag}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn parses_start_arguments() {
        let p = parse_start_args(&s(&["qwen4", "--model", "qwen4-4bit", "--ctx", "65536", "--ui", "--port", "18083"])).unwrap();
        assert_eq!(p.name.as_deref(), Some("qwen4"));
        assert_eq!(p.model.as_deref(), Some("qwen4-4bit"));
        assert_eq!(p.given, s(&["--ctx", "65536", "--ui", "--port", "18083"]));
        let p = parse_start_args(&s(&["--model=gemma-31b", "--api-key", "secret"])).unwrap();
        assert_eq!(p.name, None);
        assert_eq!(p.model.as_deref(), Some("gemma-31b"));
        assert_eq!(p.given, s(&["--api-key", "secret"]));
        let p = parse_start_args(&s(&["-m", "muse", "serve-options"])).unwrap();
        assert_eq!((p.name.as_deref(), p.model.as_deref(), p.given), (None, Some("muse"), s(&["serve-options"])));
        assert!(parse_start_args(&s(&["--model"])).is_err());
        assert!(parse_start_args(&s(&["--model="])).is_err());
    }

    #[test]
    fn reads_address_and_ui() {
        assert_eq!(address_of(&s(&["pyroclast", "serve", "--model", "x"])), ("127.0.0.1".into(), 8083));
        assert_eq!(address_of(&s(&["pyroclast", "serve", "--bind", "0.0.0.0", "--port", "8080,8081"])), ("127.0.0.1".into(), 8080));
        assert_eq!(address_of(&s(&["serve", "--bind", "192.168.1.5", "--port=9000"])), ("192.168.1.5".into(), 9000));
        assert!(!ui_enabled(&s(&["serve"])));
        assert!(ui_enabled(&s(&["serve", "--ui"])));
        assert!(ui_enabled(&s(&["serve", "--ui", "on", "--port", "1"])));
        assert!(!ui_enabled(&s(&["serve", "--ui", "off"])));
        assert!(!ui_enabled(&s(&["serve", "--ui=off"])));
        assert!(ui_enabled(&s(&["serve", "--ui=on"])) && ui_enabled(&s(&["serve", "--ui", "--port", "1"])));
    }

    #[test]
    fn redacts_api_keys() {
        let a = s(&["--ctx", "4096", "--api-key", "secret123", "--ui", "--api-key=another"]);
        let r = redact(&a);
        assert_eq!(r, s(&["--ctx", "4096", "--api-key", "...", "--ui", "--api-key=..."]));
        assert!(!shown(&a).contains("secret123") && !shown(&a).contains("another"));
        assert_eq!(shown(&s(&["--api-key", "topsecret"])), "--api-key ...");
        assert_eq!(extract_api_key(&a).as_deref(), Some("secret123"));
        assert_eq!(extract_api_key(&s(&["--api-key", "..."])), None);
        assert_eq!(clean_restart_args(&s(&["--ctx", "4096", "--api-key", "...", "--x", "1"])), s(&["--ctx", "4096", "--x", "1"]));
        assert_eq!(clean_restart_args(&s(&["--api-key=...", "--ctx", "4096"])), s(&["--ctx", "4096"]));
    }

    #[test]
    fn validates_file_names() {
        for ok in ["pyroclast-linux-x64.tar.gz", "hip-runtime-linux-x64.tar.gz", "pyroclast-windows-x64.zip", "SHA256SUMS.txt", "pyroclast_1.2.3+abc.zip", "a"] { assert!(valid_filename(ok), "{ok}"); }
        for bad in ["", ".", "..", "../x.tar.gz", "a/b.tar.gz", "a\\b.tar.gz", "a b.tar.gz", "a\tb", "-rf", ".hidden", "x..y", "a\0b", "ä.tar.gz"] { assert!(!valid_filename(bad), "{bad:?}"); }
    }

    #[test]
    fn parses_checksums() {
        let a = "a".repeat(64);
        let b = "B".repeat(64);
        let text = format!("# releases\n{a}  pyroclast-linux-x64.tar.gz\n{b} *hip-runtime-linux-x64.tar.gz\r\n{}  short\n{a}  ../evil\n{a}  good extra\n{a}  good\n", "c".repeat(63));
        assert_eq!(parse_sha256sums(&text), vec![
            ("pyroclast-linux-x64.tar.gz".to_string(), a.clone()),
            ("hip-runtime-linux-x64.tar.gz".to_string(), b.to_ascii_lowercase()),
            ("good".to_string(), a.clone()),
        ]);
        assert_eq!(sha_for(&parse_sha256sums(&text), "good").as_deref(), Some(a.as_str()));
        assert_eq!(sha_for(&parse_sha256sums(&text), "../good"), None);
    }

    #[test]
    fn checks_archive_paths() {
        for ok in [".", "./", "./pyroclast", "pyroclast", "./LICENSE", "lib/libamdhip64.so.7", "a/b.txt"] { assert!(safe_archive_path(ok), "{ok:?}"); }
        for bad in ["", "/etc/passwd", "../x", "./../x", "a/../b", "a\\b", "C:/x", "c:file", "a//b", "a\0b"] { assert!(!safe_archive_path(bad), "{bad:?}"); }
    }

    #[test]
    fn filters_settings_options() {
        let d = temp("settings");
        fs::write(d.join("settings.json"), r#"{"qwen4":{"ctx":"65536","reserve":"3","kv":"int8","bind":"0.0.0.0","kv-window":"4","hosts":"a.example,b.example","model":"evil"}}"#).unwrap();
        assert_eq!(settings_opts(&d, "qwen4", &[]), s(&["--ctx", "65536", "--reserve", "3", "--kv", "int8", "--hosts", "a.example,b.example"]));
        assert_eq!(settings_opts(&d, "qwen4", &s(&["--ctx", "32768", "--ui"])), s(&["--reserve", "3", "--kv", "int8", "--hosts", "a.example,b.example"]));
        assert_eq!(settings_opts(&d, "qwen4", &s(&["--ctx=32768", "--hosts=x"])), s(&["--reserve", "3", "--kv", "int8"]));
        assert!(settings_opts(&d, "muse", &[]).is_empty());
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn installs_only_the_announced_version() {
        assert!(is_wanted(Some("0.8.0"), Some("v0.8.0")).is_ok() && is_wanted(Some("0.8.0"), None).is_ok());
        assert!(is_wanted(Some("0.7.9"), Some("v0.8.0")).is_err() && is_wanted(None, Some("v0.8.0")).is_err());
    }

    #[test]
    fn starts_anew_with_the_same_command() {
        let again = |a: &[&str]| again_args(s(a).into_iter()).join(" ");
        assert_eq!(again(&["ui", "--browser", "on", "--port", "8091"]), "ui --port 8091 --browser off");
        assert_eq!(again(&["ui", "--browser=on", "--aside", "on"]), "ui --aside on --browser off");
        assert_eq!(again(&[]), "ui --browser off");
        assert_eq!(previous(Path::new("a/pyroclast.exe")), Path::new("a/pyroclast.exe.old"));
    }

    #[test]
    fn a_key_stays_off_the_command_line() {
        assert_eq!(without_key(&s(&["--ctx", "9", "--api-key", "secret", "--api-key=secret", "--slots", "2"])), s(&["--ctx", "9", "--slots", "2"]));
        assert!(had_key(&redact(&s(&["--api-key", "secret"]))) && had_key(&redact(&s(&["--api-key=secret"]))) && !had_key(&s(&["--ctx", "9"])));
    }

    #[test]
    fn a_restart_keeps_options_and_key() {
        let old = s(&["--port", "8094", "--api-key", "..."]);
        assert_eq!(options_again(&[], &old), s(&["--port", "8094"]));
        assert_eq!(options_again(&s(&["--api-key", "k"]), &old), s(&["--port", "8094", "--api-key", "k"]));
        assert_eq!(options_again(&s(&["--ctx", "9"]), &old), s(&["--ctx", "9"]));
        assert!(keeps_its_key(&s(&["--api-key", "k"]), true).is_ok() && keeps_its_key(&[], false).is_ok());
    }

    #[test]
    fn compares_versions() {
        assert_eq!(with_v("0.7.7"), "v0.7.7");
        assert_eq!(with_v("v0.7.7"), "v0.7.7");
        assert_eq!(with_v(" v1.2.3 "), "v1.2.3");
        assert_eq!(version_of("v0.7.7"), "0.7.7");
        use std::cmp::Ordering::*;
        assert_eq!(version_cmp("0.7.7", "v0.7.7"), Equal);
        assert_eq!(version_cmp("0.7", "0.7.0"), Equal);
        assert_eq!(version_cmp("0.7.7", "0.7.8"), Less);
        assert_eq!(version_cmp("v0.8.0", "0.7.9"), Greater);
        assert_eq!(version_cmp("1.0.0-rc1", "1.0.0-rc2"), Less);
    }

    #[test]
    fn installs_into_temp_folder() {
        let d = temp("install");
        let staged = d.join("staged");
        fs::write(&staged, b"#!/bin/sh\necho pyroclast test\n").unwrap();
        let target = d.join("bin").join("pyroclast");
        install_atomic(&staged, &target).unwrap();
        assert_eq!(fs::read(&target).unwrap(), b"#!/bin/sh\necho pyroclast test\n");
        assert!(target.is_file());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(fs::metadata(&target).unwrap().permissions().mode() & 0o777, 0o755);
        }
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn recognizes_ui_helpers() {
        assert!(is_ui_open_response(r#"{"ui":"pyroclast","open":true}"#));
        assert!(is_ui_open_response("  {\"ui\":\"pyroclast\",\"open\":false}\n"));
        assert!(!is_ui_open_response(r#"{"ui":"other","open":true}"#));
        assert!(!is_ui_open_response(r#"{"error":"not found"}"#));
        assert!(is_ui_cmdline(&s(&["pyroclast", "ui", "--browser", "on"])));
        assert!(!is_ui_cmdline(&s(&["pyroclast", "serve", "--ui"])));
        assert!(is_serve_cmdline(&s(&["pyroclast", "serve", "--model", "muse"])));
        assert_eq!(ui_port_of(&s(&["pyroclast", "ui"])), 8090);
        assert_eq!(ui_port_of(&s(&["pyroclast", "ui", "--port", "18090"])), 18090);
        assert_eq!(ui_port_of(&s(&["pyroclast", "ui", "--port=18091"])), 18091);
        assert!(should_open_browser(Some("1"), true) && should_open_browser(None, true));
        assert!(!should_open_browser(Some("0"), true) && !should_open_browser(None, false));
        assert_eq!(run_ui_json(1234, "127.0.0.1", 8090), "{\"pid\":1234,\"host\":\"127.0.0.1\",\"port\":8090}\n");
    }

    #[test]
    fn rejects_wrong_checksum() {
        use std::io::Write;
        use std::net::TcpListener;
        if !crate::ui::fetch::there() { return; }
        let body = b"hello pyroclast".to_vec();
        let served = body.clone();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            for _ in 0..2 {
                let Ok((mut sock, _)) = listener.accept() else { break };
                let mut buf = [0u8; 1024];
                let _ = sock.read(&mut buf);
                let req = String::from_utf8_lossy(&buf);
                let path = req.split_whitespace().nth(1).unwrap_or("/");
                let (status, content): (&str, &[u8]) = if path == "/ok/file.bin" { ("200 OK", &served) } else { ("404 Not Found", b"not found") };
                let _ = write!(sock, "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", content.len());
                let _ = sock.write_all(content);
            }
        });
        let d = temp("checksum");
        let expected = d.join("expected.bin");
        fs::write(&expected, &body).unwrap();
        let good = crate::ui::fetch::sha256_file(&expected).unwrap();
        let url = format!("http://127.0.0.1:{port}/ok/file.bin");
        let bad_dest = d.join("bad.bin");
        let err = download_checked(&url, &bad_dest, &"0".repeat(64)).unwrap_err();
        assert!(err.contains("SHA-256 mismatch"), "{err}");
        assert!(!bad_dest.exists());
        let dest = d.join("good.bin");
        download_checked(&url, &dest, &good).unwrap();
        assert_eq!(fs::read(&dest).unwrap(), body);
        let _ = server.join();
        let _ = fs::remove_dir_all(&d);
    }
}
