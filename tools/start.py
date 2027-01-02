"""Starts and stops the Pyroclast server on Linux, as pyroclast.ps1 does on Windows. Called by pyroclast.sh:

  ./pyroclast.sh start [NAME] [--model MODEL] [any engine option ...]   a server that runs with other options is stopped first
  ./pyroclast.sh stop
  ./pyroclast.sh status
  ./pyroclast.sh restart                                                with the model and options of the last start, or the model that the page has started since

MODEL is any name or path the engine accepts. Without --model, NAME is the model; with it, NAME is only a label for the
log and settings.json. Without both, the model is nemochonk. All other options go to the engine as they are, and they win
over settings.json, which holds the settings chosen on the page. Options given to restart replace the old ones.
Needs nothing but Python.
"""
import argparse, json, os, re, signal, socket, subprocess, sys, time, urllib.error, urllib.request

ROOT = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
EXE, LOGS, PORT = os.path.join(ROOT, "target", "release", "pyroclast"), os.path.join(ROOT, "logs"), 8083
# Only nicer names for the log. A model that is not listed here works too.
MODELS = {"nemochonk": "NemoChonk Nano 95B MXFP4_MOE", "qwen4": "Qwen4 35B-A3B UD-Q8_K_XL", "qwen4-4bit": "Qwen4 35B-A3B UD-Q4_K_XL", "qwen4-3bit": "Qwen4 35B-A3B UD-Q3_K_XL", "qwen4-unbound": "Qwen4 35B-A3B Unbound v2.0 Q4_K_M-Paired",
          "muse": "Muse Glimmer 1.5 30B Q4_K_M", "muse-int4": "Muse Glimmer 1.5 30B INT4", "muse-3bit": "Muse Glimmer 1.5 30B GSQ-RCO IQ3_XXS",
          "flash-next": "Qwen3.8-Flash-Next UD-Q4_K_XL", "deepseek": "DeepSeek V4.1 Flash 1214 GSQ-RCO IQ2_XXS",
          "gemma-31b-qat": "Gemma 4 31B QAT UD-Q4_K_XL", "gemma-31b": "Gemma 4 31B Q4_K_S", "gemma-26b-qat": "Gemma 4 26B-A4B QAT UD-Q4_K_XL", "gemma-26b": "Gemma 4 26B-A4B UD-Q4_K_M", "gemma-26b-8bit": "Gemma 4 26B-A4B UD-Q8_K_XL",
          "hy4": "Hy4.1 Flash IQ2_M"}
KNOWN = ("ctx", "kv-spill", "kv-window", "kv", "reserve", "card", "ram", "table", "ssd", "learn", "park", "eyes", "draft", "guess", "swaps", "belt", "chunk", "prefill-cpu-cost", "threads", "slots", "turns", "keep-chats", "lan", "lan-bind", "lan-port", "picture-tokens", "temp", "top-p", "hosts")
# The options that may come from settings.json are those above. The command line is not limited to them.
# A restart may come from another terminal, which may not have these. So they are kept from the start before.
KEPT = re.compile(r"(PYROCLAST_(?!PAGE)|HSA_|HIP_|ROCR_|GPU_|AMD_)\w+|LD_LIBRARY_PATH|PYTHONPATH")
NOTE = os.path.join(LOGS, "start.json")  # the last start: process, those variables, name, model and options
WEB = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never ask a proxy for our own server


def say(name, text):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} [{name}] {text}"; print(line, flush=True)
    with open(os.path.join(LOGS, "start.log"), "a", encoding="utf8") as f: f.write(line + "\n")


def value(line, option, default):
    """The last value of an option, as in the Rust parser; --option VALUE and --option=VALUE both work."""
    found = default
    for i, x in enumerate(line):
        if x == option and i + 1 < len(line): found = line[i + 1]
        elif x.startswith(option + "="): found = x[len(option) + 1:]
    return found


def has_option(args, option):
    """Whether an option was given, including an empty value."""
    return any(x == option or x.startswith(option + "=") for x in args)


def served_ui(line):
    """Whether the server process also hosts the page."""
    return has_option(line, "--ui") and value(line, "--ui", "on") != "off"


def saved_api_key():
    """The server-wide key saved on the Setup page, if there is one."""
    data = os.environ.get("PYROCLAST_DATA")
    root = data if data else ROOT
    try:
        with open(os.path.join(root, "ui.json"), encoding="utf-8-sig") as f:
            key = json.load(f).get("api_key", "")
        return key if isinstance(key, str) else ""
    except (OSError, ValueError, AttributeError):
        return ""


def process_started(pid):
    """A stable identity for this exact process, independent of PID reuse."""
    try:
        with open("/proc/sys/kernel/random/boot_id", encoding="utf8") as f: boot = f.read().strip()
        with open(f"/proc/{pid}/stat", encoding="utf8") as f: fields = f.read().rpartition(")")[2].split()
        if not boot or len(fields) <= 19: return None
        return f"linux:{boot}:{fields[19]}"
    except OSError: return None


def shown(args):
    """Options for a log, with an API key hidden."""
    out, hide = [], False
    for x in args:
        if hide:
            out.append("<redacted>"); hide = False
        elif x == "--api-key":
            out.append(x); hide = True
        elif x.startswith("--api-key="):
            out.append("--api-key=<redacted>")
        else:
            out.append(x)
    return out


def address(line):
    """Where the server with this command line answers: (host, port)."""
    bind = value(line, "--bind", "127.0.0.1")
    return "127.0.0.1" if bind in ("0.0.0.0", "::", "localhost") else bind, int(value(line, "--port", PORT))


def full(x):
    """The engine runs in ROOT, so relative paths to files that exist are made absolute."""
    return os.path.abspath(x) if (os.sep in x or x.endswith(".gguf")) and os.path.exists(x) else x


def full_args(args):
    """Make paths absolute, except for an API key, which is not a path."""
    out, key = [], False
    for x in args:
        if key: out.append(x); key = False
        elif x == "--api-key": out.append(x); key = True
        elif x.startswith("--api-key="): out.append(x)
        else: out.append(full(x))
    return out


def chosen(name, given):
    """The options from settings.json, without those on the command line. Only known names and plain values get through."""
    have = {x.split("=")[0] for x in given}
    try:
        with open(os.path.join(ROOT, "settings.json"), encoding="utf-8-sig") as f: mine = json.load(f).get(name) or {}
        return [x for o, v in mine.items() if o in KNOWN and "--" + o not in have and re.fullmatch(r"\w[\w.-]*(,\w[\w.-]*)*" if o == "hosts" else r"[\w.]+", str(v)) and (o != "kv-window" or mine.get("kv-spill")) for x in ("--" + o, str(v))]
    except FileNotFoundError: return []
    except (OSError, ValueError, AttributeError): say(name, "settings.json cannot be read and is ignored"); return []


def last():
    """What the last start wrote down."""
    try:
        with open(NOTE, encoding="utf8") as f: note = json.load(f)
        return note if isinstance(note, dict) else {}
    except (OSError, ValueError): return {}


def servers():
    """The servers of this folder, on any port: {process id: command line}."""
    out = {}
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            exe = os.readlink(f"/proc/{pid}/exe").replace(" (deleted)", "")  # that is what Linux adds after a new build
            with open(f"/proc/{pid}/cmdline", "rb") as f: line = f.read().decode("utf8", "replace").split("\0")[:-1]
        except OSError: continue
        if exe == EXE and "serve" in line: out[int(pid)] = line
    return out


def health(host, port):
    try: b = WEB.open(f"http://{host}:{port}/health", timeout=3).read()
    except urllib.error.HTTPError as e: b = e.read()  # 503 while the model loads
    except OSError: return None
    try: h = json.loads(b); return h if h.get("engine") == "pyroclast" else None
    except (ValueError, AttributeError): return None


def over(pid):
    """Whether no thread of a process is left. One that ends loses its exe at once, but closes its port only after it has given back its memory."""
    try: threads = os.listdir(f"/proc/{pid}/task")
    except OSError: return True
    for t in threads:
        try:
            with open(f"/proc/{pid}/task/{t}/stat") as f: state = f.read().rpartition(") ")[2][:1]
        except OSError: continue
        if state not in ("Z", "X"): return False
    return True


def stop():
    old = set()
    for how, tries in ((signal.SIGTERM, 60), (signal.SIGKILL, 20)):
        for pid in servers():
            old.add(pid)
            try: os.kill(pid, how)
            except ProcessLookupError: pass
        for _ in range(tries):
            if all(map(over, old)): return True
            time.sleep(.5)
    return False


def open_page(name, env, line=()):
    """The page in the browser: opened once, however often this is called. PYROCLAST_PAGE=0 switches it off."""
    if served_ui(line): say(name, "the page: http://{}:{}".format(*address(line))); return  # the server has it itself
    if os.environ.get("PYROCLAST_PAGE") == "0": return
    key = value(line, "--api-key", None)
    if key: env = {**env, "PYROCLAST_API_KEY": key}  # the page asks the server too
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")): say(name, "the page: http://127.0.0.1:8090 (from another PC: ssh -L 8090:127.0.0.1:8090)")
    subprocess.Popen([EXE, "ui", "--aside", "on"], cwd=ROOT, env={**os.environ, **env}, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)


def start(name, model, given, again):
    if not os.path.exists(EXE): say(name, f"not built: {EXE} (run cargo build --release)"); return 1
    opts = chosen(name, given)
    line = [EXE, "serve", "--model", model, *opts, *given]; host, port = address(line)
    env = {k: v for k, v in os.environ.items() if KEPT.fullmatch(k)}
    previous = last() if again else {}
    old_env = previous.get("env", {})
    if not isinstance(old_env, dict): old_env = {}
    # A key saved by us is not an environment override on a later restart.
    if previous.get("api_key_from_saved"): old_env = {k: v for k, v in old_env.items() if k != "PYROCLAST_API_KEY"}
    env = {**old_env, **env}
    # An explicit option or the environment wins. Otherwise the saved key is
    # passed to a plain engine. A served UI reads ui.json itself; its keeper
    # passes the configured key to the child engine.
    use_saved = not has_option(given, "--api-key") and "PYROCLAST_API_KEY" not in env
    served = served_ui(line)
    saved_key = saved_api_key() if use_saved else ""
    if use_saved and not served: env["PYROCLAST_API_KEY"] = saved_key
    page_env = env.copy()
    if use_saved: page_env.pop("PYROCLAST_API_KEY", None)
    else:
        explicit = value(given, "--api-key", None)
        if explicit is not None: page_env["PYROCLAST_API_KEY"] = explicit
    if not again and line in servers().values(): open_page(name, page_env, line); say(name, "already running"); return 0
    if not stop(): say(name, "the old Pyroclast process does not end"); return 1
    with socket.socket() as s:
        s.settimeout(3)
        if s.connect_ex((host, port)) == 0: say(name, f"port {port} is used by another program"); return 1
    for f in ("server", "engine"):
        if os.path.exists(f"{LOGS}/{f}.log"): os.replace(f"{LOGS}/{f}.log", f"{LOGS}/{f}.prev.log")
    say(name, f"starting Pyroclast ({MODELS.get(model, model)}) on http://{host}:{port}/v1" + (f", options: {' '.join(shown(opts + given))}" if opts or given else ""))
    with open(f"{LOGS}/server.log", "wb") as out, open(f"{LOGS}/engine.log", "wb") as err:  # a session of its own: closing the terminal does not end it
        p = subprocess.Popen(line, cwd=ROOT, env={**os.environ, **env}, stdin=subprocess.DEVNULL, stdout=out, stderr=err, start_new_session=True)
    note_env = env.copy()
    if use_saved: note_env.pop("PYROCLAST_API_KEY", None)
    # The page uses this only while the recorded pid is the listener. It is the
    # actual key, including an explicitly empty one, not just the saved setting.
    actual_key = value(given, "--api-key", None)
    if actual_key is None: actual_key = saved_key if use_saved else env.get("PYROCLAST_API_KEY", "")
    with open(os.open(NOTE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf8") as f: json.dump(dict(pid=p.pid, env=note_env, api_key_from_saved=use_saved, api_key=actual_key, process_started=process_started(p.pid), name=name, model=model, args=given), f)
    open_page(name, page_env, line)
    for i in range(300):
        time.sleep(1)
        if p.poll() is not None:
            say(name, f"exited during start (code {p.returncode}); see logs/engine.log")
            with open(f"{LOGS}/engine.log", encoding="utf8", errors="replace") as f: print("".join(f.readlines()[-8:]))
            return 1
        h = health(host, port)
        if h and h.get("status") == "ok":
            say(name, f"ready after {i + 1} s (Pyroclast, context {h.get('max_ctx')}" + (f", {h['vram_experts']} of {h['total_experts']} experts in VRAM)" if h.get("total_experts") else ")")); return 0
    say(name, "not ready after 5 min"); return 1


def parse_args():
    """(command, name, model, options for the engine)"""
    ap = argparse.ArgumentParser(prog="pyroclast.sh", usage="%(prog)s COMMAND [NAME] [--model MODEL] [any engine option ...]",
                                 description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("command", choices=("start", "stop", "status", "restart"))
    ap.add_argument("-m", "--model", help="any model name or path the engine accepts")
    ap.add_argument("--port", type=int, help=f"default: {PORT}")
    ap.add_argument("--bind", metavar="ADDRESS", help="default: 127.0.0.1")
    argv = sys.argv[1:]
    # NAME is taken out first, so that argparse cannot mistake the value of an engine option for it.
    name = argv.pop(1) if len(argv) > 1 and not argv[0].startswith("-") and not argv[1].startswith("-") else None
    args, given = ap.parse_known_args(argv)
    if args.bind: given = ["--bind", args.bind, *given]
    if args.port is not None: given = ["--port", str(args.port), *given]
    return args.command, name, args.model and full(args.model), full_args(given)


def main():
    do, name, model, given = parse_args(); runs = servers() if os.path.isdir("/proc/self") else {}
    if do == "status":
        for line in runs.values():
            host, port = address(line); h = health(host, port)
            print(f"running: {value(line, '--model', 'nemochonk')} on http://{host}:{port}/v1 ({h['status'] if h else 'does not answer'})")
        if not runs: print("nothing is running")
        return 0
    os.makedirs(LOGS, exist_ok=True)
    if do == "stop": return 0 if stop() else 1
    if do == "restart":
        old, asked = last(), model or name
        if not asked and runs and old.get("pid") not in runs: old = {}  # the page has started another one since
        if old.get("model") and (not asked or asked in (old.get("name"), old["model"])):
            name, model, given = old.get("name"), old["model"], given or old.get("args", [])
        elif not asked and runs: model = value(next(iter(runs.values())), "--model", "nemochonk")
    model = model or (full(name) if name else "nemochonk")
    return start(name or model, model, given, do == "restart")


if __name__ == "__main__":
    try: sys.exit(main())
    except KeyboardInterrupt: print("Pyroclast goes on by itself; ./pyroclast.sh stop ends it."); sys.exit(130)
