"""Pyroclast's terminal UI: state, speed, card, requests, logs and how to connect a program, on numbered pages in the terminal you are in.

    python tools/tui.py [--port 9931]

Finds the Pyroclast that runs by itself; --port names one. It only reads: the server's /health, /stats and /metrics, the logs, and the sensors of the system and the graphics driver.
Q closes it, Pyroclast goes on. The sensors and the polling are those of the live display (monitor.py). The layout follows the terminal monitor of Strata (github.com/Niko1221/Strata).
Needs Python with psutil.
"""
import ctypes as C, json, os, re, subprocess, sys, textwrap, threading, time
from collections import deque
try: import psutil, monitor as m
except ImportError as e: sys.exit(f"The terminal UI needs Python with psutil (pip install psutil): {e}")
from monitor import S, GIB, WIN, c, fit, width, bar, block, count, span, mix, NAME, TITLE, TEXT, DIM, LINE, GOOD, WARN, BAD, FLAME, EMBER, RUST, ASH, PAPER

SMALL = (80, 24)  # columns and lines it needs at least
BACK = f"\x1b[0;48;2;{PAPER[0]};{PAPER[1]};{PAPER[2]}m"


# ---------------------------------------------------------------- what the live display does not keep
class More:
    def __init__(s):
        s.port = None; s.url = "http://127.0.0.1:8083"; s.args = []; s.version = s.model_id = s.note = ""; s.noted = 0.0
        s.requests = deque(maxlen=500); s.last = None; s.sel = {}; s.hist = {k: deque(maxlen=200) for k in ("speed", "load", "vram", "hot", "power", "cpu", "ram")}; s.chart = deque(maxlen=200)


X = More()


def option(line, name, other):
    return line[line.index(name) + 1] if name in line[:-1] else other


def find_server():
    """The Pyroclast that serves on the wanted port, or on any."""
    for p in psutil.process_iter(["name"]):
        if (p.info["name"] or "").lower() not in ("pyroclast.exe", "pyroclast"): continue
        try: line = p.cmdline(); exe = p.exe()
        except psutil.Error: continue
        ports = option(line, "--port", "8083,8082").split(",")
        if "serve" not in line or X.port and X.port not in ports: continue
        bind = option(line, "--bind", "127.0.0.1"); host = "127.0.0.1" if bind in ("0.0.0.0", "::", "localhost") else f"[{bind}]" if ":" in bind else bind
        X.args = line; X.url = m.URL = f"http://{host}:{X.port or ports[0]}"; X.last = None
        logs = os.path.join(os.path.dirname(exe), "..", "..", "logs")  # of the Pyroclast that runs, which may be another copy than this one
        if os.path.isdir(logs): m.LOGS = os.path.normpath(logs)
        return p


def get(path, timeout=5, ask=m.get):
    """The live display asks for /stats several times a second. What it says about the last answer becomes a line in the list of requests."""
    text = ask(path, timeout)
    try:
        if path == "/health": h = json.loads(text); X.version, X.model_id = h.get("version", ""), h.get("model", "")
        elif path == "/stats": finished(json.loads(text).get("last"))
    except (ValueError, KeyError, TypeError, AttributeError): pass
    return text


def finished(l):
    if not l or l == X.last: return
    first, X.last = X.last is None and S.state == "loading", l
    r = dict(at=time.time(), prompt=l["cache_n"] + l["prompt_n"], reused=l["cache_n"], output=l["predicted_n"], tps=l["predicted_per_second"], read_tps=l["prompt_per_second"],
             seconds=(l["prompt_ms"] + l["predicted_ms"]) / 1000, drafted=l["draft_n"], accepted=l["draft_n_accepted"], experts=l.get("expert_n", 0), there=l.get("expert_n_vram", 0))
    if r["experts"]: S.hit = r["there"] / r["experts"]
    S.read = (l["prompt_n"], r["prompt"], l["prompt_ms"] / 1000); S.write = (r["output"], r["tps"])
    if not first: X.requests.appendleft(r)  # one from before the start: nobody knows when it was


def remember(save, load=m.remember):
    if not save: load(False)  # writing the file is the live display's business


m.find_server, m.get, m.remember = find_server, get, remember


def sample():
    """Once a second, for the small charts."""
    while True:
        g = S.gpu or {}; speed = S.speed() if S.state == "writing" else 0.0
        for k, v in dict(speed=speed, load=g.get("load"), vram=S.vram_used / GIB if S.dedicated else None, hot=g.get("hot") or g.get("temp"), power=g.get("power") or g.get("asic"), cpu=S.cpu, ram=S.ram.percent if S.ram else None).items(): X.hist[k].append(v or 0)
        X.chart.append((S.state, speed)); time.sleep(1)


# ---------------------------------------------------------------- page 1
def spark(values, w, top, rgb):
    v = list(values)[-w:]; top = max(top, max(v, default=0), .001)
    return c(ASH, "▁" * (w - len(v))) + c(rgb, "".join("▁▂▃▄▅▆▇█"[max(0, min(7, round(x / top * 7)))] for x in v))


def tile(title, value, sub, values, top, w, rgb=FLAME):
    i = w - 4; title = title[:w - 6]
    return [c(LINE, "╭─ ") + c(DIM, title) + c(LINE, " " + "─" * (w - 5 - len(title)) + "╮")] + [c(LINE, "│ ") + fit(x, i) + c(LINE, " │") for x in (c(NAME, value, True), c(DIM, sub), spark(values, i, top, rgb))] + [c(LINE, "╰" + "─" * (w - 2) + "╯")]


def state_line(w):
    at = {"idle": "Idle", "reading": "Reading", "writing": "Writing", "loading": "Loading", "stopped": "Stopped"}[S.state]; now = time.time()
    s = c(FLAME, "State", True) + "  " + "  ".join(c(BAD if x == "Stopped" else FLAME, f"[{x}]", True) if x == at else c(DIM, x) for x in ("Idle", "Reading", "Writing", "Loading", "Stopped"))
    right = {"writing": f"{S.total - S.first:,} tokens in {span(now - S.began)}", "reading": f"for {now - S.began:.1f} s", "loading": S.stage, "stopped": "waiting for a Pyroclast to start"}.get(S.state, f"running for {span(now - S.seen)}")
    if S.active > 1: right += f", {S.active - 1} waiting"
    return fit(s, max(0, w - len(right) - 1)) + " " + c(TEXT, right)


def request_row(r, wide):
    """Without a request the heading. A narrow terminal has no room for all columns."""
    share = lambda a, b: f"{a / b:.0%}" if b else "-"
    if not r: return c(DIM, f"{'TIME':<8}{'PROMPT':>9}" + f"{'REUSED':>9}" * wide + f"{'OUTPUT':>8}{'TOK/S':>8}" + f"{'DURATION':>10}" * wide + f"{'VRAM HIT':>10}{'DRAFT OK':>10}")
    return c(TEXT, time.strftime("%H:%M:%S", time.localtime(r["at"])) + f"{r['prompt']:>9,}" + f"{r['reused']:>9,}" * wide + f"{r['output']:>8,}") + c(NAME, f"{r['tps']:>8.1f}", True) \
        + c(TEXT, f"{r['seconds']:>8.1f} s" * wide + f"{share(r['there'], r['experts']):>10}{share(r['accepted'], r['drafted']):>10}")


def view_overview(w, h):
    g, H_, card = S.gpu or {}, X.hist, m.size_of_card() / GIB; tw = (w - 3) // 4; live = S.state == "writing"
    speed = S.speed() if live else S.write[1] if S.write else 0; hot = g.get("hot") or g.get("temp") or 0; power = g.get("power") or g.get("asic") or 0
    rows = [[tile("Speed", f"{speed:.1f} tok/s" if speed else "-", "now" if live else "last answer", H_["speed"], 50, tw),
             tile("GPU load", f"{g['load']} %" if "load" in g else "-", f"{g['clock']:,} MHz" if g.get("clock") else "", H_["load"], 100, tw),
             tile("VRAM", f"{S.vram_used / GIB:.1f} / {card:.0f} GiB" if S.dedicated else "-", f"{S.fit:,} experts" if S.experts else "all programs", H_["vram"], card, tw),
             tile("GPU hot spot", f"{hot} °C" if hot else "-", "of 110 °C", H_["hot"], 110, tw, BAD if hot >= 105 else WARN if hot >= 95 else EMBER)],
            [tile("GPU power", f"{power} W" if power else "-", f"{S.wh:.1f} Wh so far", H_["power"], 300, tw, EMBER),
             tile("CPU", f"{S.cpu:.0f} %", f"Pyroclast {S.own_cpu:.0f} %", H_["cpu"], 100, tw),
             tile("RAM", f"{(S.ram.total - S.ram.available) / GIB:.1f} / {S.ram.total / GIB:.0f} GiB" if S.ram else "-", f"{S.ram.available / GIB:.1f} GiB free" if S.ram else "", H_["ram"], 100, tw, RUST),
             tile("Prompts read", f"{S.read[0] / S.read[2]:,.0f} tok/s" if S.read and S.read[2] else "-", f"{S.read[0]:,} tokens" if S.read else "", [r["read_tps"] for r in reversed(X.requests)], 1, tw, EMBER)]]
    out = [state_line(w)]
    for r in rows: out += [" ".join(x) for x in zip(*r)]
    room = h - len(out)
    if room >= 15: out += ["", c(FLAME, "Writing speed", True) + c(DIM, f"  last {span(min(len(X.chart), w - 6))}, ") + c(EMBER, "░") + c(DIM, " reading")] + m.chart(X.chart, w - 6, 4); room -= 6
    wide = w >= 105; half = w - (73 if wide else 54); used = X.requests[0]["prompt"] + X.requests[0]["output"] if X.requests else 0
    left = [c(FLAME, "Last chat", True) + c(TEXT, f"  {count(used)} of {count(S.ctx)}" if S.ctx else "  -"), bar(used / S.ctx if S.ctx else 0, half - 2, FLAME),
            c(FLAME, "Experts in VRAM" if w >= 90 else "Experts", True) + c(TEXT, f"  {S.fit:,} of {S.experts:,}" if S.experts else "  the whole model" if S.ready else "  -"), bar(S.fit / S.experts if S.experts else float(S.ready), half - 2, EMBER)]
    kept, read = S.m.get("prompt_tokens_cached_total", 0), S.m.get("prompt_tokens_total", 0)
    left += [c(FLAME, "Prompts remembered", True) + c(TEXT, f"  {kept / (kept + read):.0%}" if kept + read else "  -"), bar(kept / (kept + read) if kept + read else 0, half - 2, RUST)]
    right = [c(FLAME, "Recent requests", True), request_row(None, wide)] + [request_row(r, wide) for r in list(X.requests)[:max(0, room - 2)]]
    if not X.requests: right.append(c(DIM, "none since this was opened"))
    n = min(room, max(len(left), len(right)))
    return out + [fit(a, half) + " " + b for a, b in zip((left + [""] * n)[:n], (right + [""] * n)[:n])]


# ---------------------------------------------------------------- pages 2 to 5
# ---------------------------------------------------------------- requests
def view_requests(w, h):
    rows = list(X.requests)
    if not rows: return [c(TEXT, "No requests yet."), "", c(DIM, "Each answer gets a line here, from the moment this window was opened.")][:h]
    room = max(1, h - 3); at = X.sel["requests"] = max(0, min(X.sel.get("requests", 0), len(rows) - room))
    wide = (8, 9, 9, 7, 8, 9, 11, 12)  # 80 with the gaps
    def line(*cells): return " ".join(str(x).rjust(n) for x, n in zip(cells, wide))
    def num(x, form="{:,.0f}"): return form.format(x) if x else "-"
    def kept(a, d): return f"{a / d:.0%}" if d else "-"
    def cells(r):
        g = lambda k: r.get(k) or 0
        return (num(g("prompt")), f"{g('reused'):,.0f}", f"{g('output'):,.0f}", num(g("read_tps")), num(g("tps"), "{:.1f}"), span(g("seconds")), kept(g("accepted"), g("drafted")))
    out = [c(DIM, line("TIME", "PROMPT", "REUSED", "OUTPUT", "READ T/S", "WRITE T/S", "DURATION", "GUESSES KEPT"))]
    for r in rows[at:at + room]: out.append(c(TEXT, line(time.strftime("%H:%M:%S", time.localtime(r.get("at") or 0)), *cells(r))))
    total = lambda k: sum(r.get(k) or 0 for r in rows)
    def rate(pairs):  # all tokens by all seconds, so that long requests count for more
        pairs = [(n, v) for n, v in pairs if n > 0 and v]; return sum(n for n, _ in pairs) / sum(n / v for n, v in pairs) if pairs else 0
    whole = dict({k: total(k) for k in ("prompt", "reused", "output", "seconds", "accepted", "drafted")}, tps=rate([(r.get("output") or 0, r.get("tps")) for r in rows]),
                 read_tps=rate([((r.get("prompt") or 0) - (r.get("reused") or 0), r.get("read_tps")) for r in rows]))
    more = f"{at + 1} to {min(len(rows), at + room)} of {len(rows)}, up/down scrolls" if len(rows) > room else f"{len(rows)} request{'s' * (len(rows) != 1)} since this window was opened"
    return out + [c(TITLE, line("ALL", *cells(whole)), True), c(DIM, more)]


def press_requests(k):
    if k in ("up", "down"): X.sel["requests"] = max(0, X.sel.get("requests", 0) + (1 if k == "down" else -1))


# ---------------------------------------------------------------- engine
def settings(args):
    """The --name value pairs of the server's command line, secrets hidden."""
    out, i, args = [], 0, [str(a) for a in args or []]
    while i < len(args):
        a = args[i]; i += 1
        if not a.startswith("--"): continue
        name, eq, value = a.partition("=")
        if not eq and i < len(args) and not args[i].startswith("--"): value = args[i]; i += 1
        if value and re.search(r"key|token|password|secret|auth", name, re.I): value = "****"
        out.append(f"{name} {value}".strip())
    return out


def view_engine(w, h):
    g = lambda k: S.m.get(k) or 0
    def row(name, value, rgb=TEXT): return c(DIM, name.ljust(22)) + (value if "\x1b" in value else c(rgb, value))
    def share(part, more=""): return bar(part, max(10, min(40, w - 62)), EMBER) + c(TEXT, f" {part:.0%}") + c(DIM, more)
    def rate(n, s): return f"{n / s:,.1f} tokens/s" if n and s else "-"
    fits, experts = S.fit or 0, S.experts or 0
    read, kept, wrote = g("prompt_tokens_total"), g("prompt_tokens_cached_total"), g("tokens_predicted_total")
    out = [row("Model", S.model or X.model_id or "-", NAME), row("Version", X.version or "-"),
           row("State", S.state or "-", BAD if S.state == "stopped" else GOOD), row("Running for", span(max(0, time.time() - S.seen)) if S.pid else "-"),
           row("Context", f"{S.ctx:,} tokens" if S.ctx else "-"),
           row("Experts on the card", share(fits / experts, f"  {fits:,} of {experts:,}") if experts else "none, or not known yet"),
           row("Experts used there", share(S.hit, "  of those the last answer needed") if S.hit is not None else "-"),
           row("Tokens per pass", f"{S.step:.2f} in the last answer" if S.step else "-"),
           row("Read since start", f"{read:,.0f} tokens, {rate(read, g('prompt_seconds_total'))}"),
           row("Written since start", f"{wrote:,.0f} tokens, {rate(wrote, g('tokens_predicted_seconds_total'))}"),
           row("Prompts from memory", share(kept / (kept + read), f"  {count(kept)} tokens not read again") if kept + read else "-"),
           row("Requests now", f"{g('requests_processing'):.0f}"), c(TITLE, "Start settings", True)]
    # a setting stays in one piece, unless it is longer than the line
    lines, now = [], ""
    for s in settings(X.args):
        if now and len(now) + 3 + len(s) > w: lines.append(now); now = ""
        now = now + "   " + s if now else s
        while len(now) > w: lines.append(now[:w]); now = now[w:]
    lines += [now] if now else []
    return (out + [c(TEXT, l) for l in lines or ["Not known: the server is not running, or its command line cannot be read."]])[:h]


# ---------------------------------------------------------------- logs
LOG_FILES, LOG_KEPT = ("server.log", "engine.log"), {}
CONTROL = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)?|\x1b\[[0-?]*[ -/]*[@-~]|\x1b.?|[\x00-\x08\x0a-\x1f\x7f-\x9f]")


def log_lines(path):
    """The lines in the last 64 KB, read again only when the file has changed. None if there is no file."""
    try:
        st = os.stat(path); mark = path, st.st_size, st.st_mtime
        if LOG_KEPT.get("mark") != mark:
            at = max(0, st.st_size - 65536); lines = m.read_shared(path, at)[0].splitlines()
            LOG_KEPT.update(mark=mark, lines=[CONTROL.sub("", l).replace("\t", "    ") for l in lines[at > 0:]])  # the first line may be cut
        return LOG_KEPT["lines"]
    except OSError: return None


def view_logs(w, h):
    name = LOG_FILES[X.sel.get("log_file", 0) % 2]; lines = log_lines(os.path.join(m.LOGS, name))
    head = c(TITLE, name, True) + c(DIM, f"   f shows {LOG_FILES[1 - LOG_FILES.index(name)]}, up/down scrolls")
    if lines is None: return [head, "", c(TEXT, "There is no such file."), c(DIM, "Logs exist only when Pyroclast was started by pyroclast.ps1 or pyroclast.sh.")][:h]
    room = max(1, h - 1); back = X.sel["logs"] = max(0, min(X.sel.get("logs", 0), len(lines) - room)); end = len(lines) - back
    if back: head += c(WARN, f"   {back} lines below")
    return [head] + ([c(BAD if re.search(r"error|failed|panic", l, re.I) else TEXT, l) for l in lines[max(0, end - room):end]] or [c(DIM, "Nothing in it yet.")])


def press_logs(k):
    if k in ("up", "down"): X.sel["logs"] = max(0, X.sel.get("logs", 0) + (1 if k == "up" else -1))
    elif k == "f": X.sel["log_file"] = 1 - X.sel.get("log_file", 0) % 2; X.sel["logs"] = 0


# ---------------------------------------------------------------- connect
def snippets():
    url, name, q = (X.url or m.URL) + "/v1", X.model_id or S.model or "pyroclast", json.dumps
    limit = f', "limit": {{ "context": {S.ctx}, "output": {min(32000, S.ctx // 4)} }}' if S.ctx else ""
    opencode = f"""{{
  "$schema": "https://opencode.ai/config.json",
  "provider": {{ "pyroclast": {{
    "npm": "@ai-sdk/openai-compatible", "name": "Pyroclast",
    "options": {{ "baseURL": {q(url)}, "apiKey": "any" }},
    "models": {{ {q(name)}: {{ "name": {q(name)}{limit} }} }}
  }} }}
}}"""
    env = '$env:OPENAI_BASE_URL = "{}"\n$env:OPENAI_API_KEY = "any"' if os.name == "nt" else 'export OPENAI_BASE_URL="{}"\nexport OPENAI_API_KEY="any"'
    body = q(q({"model": name, "messages": [{"role": "user", "content": "Hello"}]}))  # quoted twice: once as JSON, once for the shell
    python = f"""from openai import OpenAI
client = OpenAI(base_url={q(url)}, api_key="any")
answer = client.chat.completions.create(model={q(name)}, messages=[{{"role": "user", "content": "Hello"}}])
print(answer.choices[0].message.content)"""
    return [("OpenCode", "goes into opencode.json", opencode), ("Any OpenAI client", "PowerShell" if os.name == "nt" else "shell", env.format(url)),
            ("curl", "command prompt (cmd)" if os.name == "nt" else "shell", f'curl {url}/chat/completions -H "Content-Type: application/json" -d {body}'),
            ("Python", "pip install openai", python)]


def view_connect(w, h):
    all_, at = snippets(), X.sel.get("connect", 0) % 4
    out = [c(DIM, "Address ") + c(NAME, (X.url or m.URL) + "/v1", True) + c(DIM, "   Context ") + c(TEXT, f"{S.ctx:,} tokens" if S.ctx else "not known yet"),
           c(DIM, "Model   ") + c(NAME, X.model_id or S.model or "not known yet"), ""]
    for i, (name, where, _) in enumerate(all_): out.append(c(FLAME if i == at else DIM, "> " if i == at else "  ") + c(NAME if i == at else TEXT, name.ljust(20), i == at) + c(DIM, where))
    out.append(c(DIM, "up/down picks one, c copies it. Nothing is changed on this PC."))
    return (out + [c(TITLE, l[i:i + w]) for l in all_[at][2].splitlines() for i in range(0, max(1, len(l)), w)])[:h]


def press_connect(k):
    at = X.sel.get("connect", 0) % 4
    if k in ("up", "down"): X.sel["connect"] = (at + (1 if k == "down" else -1)) % 4
    elif k == "c":
        name, _, text = snippets()[at]; ok = False
        for cmd in [["clip"]] if os.name == "nt" else [["wl-copy"], ["xclip", "-selection", "clipboard"], ["xsel", "-ib"]]:
            try: ok = subprocess.run(cmd, input=text.encode("utf-16le" if os.name == "nt" else "utf8"), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3).returncode == 0
            except (OSError, subprocess.SubprocessError): continue
            if ok: break
        X.note = f"Copied: {name}" if ok else "Could not copy" if os.name == "nt" else "Could not copy: install wl-copy, xclip or xsel"


# ---------------------------------------------------------------- the picture and the keys
PAGES = [("Overview", view_overview, None), ("Requests", view_requests, press_requests), ("Engine", view_engine, None), ("Logs", view_logs, press_logs), ("Connect", view_connect, press_connect)]


def frame(page, w, h, frozen):
    said, rgb = {"idle": ("Ready", GOOD), "reading": ("Reading the prompt", EMBER), "writing": ("Writing an answer", FLAME), "loading": ("Loading", WARN)}.get(S.state, ("Not running", BAD))
    right = c(rgb, "● " + said) + "  " + (c(WARN, "[FROZEN]", True) if frozen else c(FLAME, "[LIVE]", True))
    top = c(FLAME, "PYROCLAST", True) + "  " + c(DIM, X.url) + "  " + c(NAME, S.model or "", True) + (c(DIM, f"  {S.ctx // 1024}K") if S.ctx else "")
    tabs = "  ".join(c(FLAME, f"[{i + 1} {p[0]}]", True) if i == page else c(TEXT, f" {i + 1} {p[0]} ") for i, p in enumerate(PAGES))
    out = [fit(top, w - width(right) - 1) + " " + right, tabs, c(LINE, "─" * w)]
    note = X.note if time.time() - X.noted < 4 else ""
    keys = "1-5 pages   ↑↓ scroll or choose   " + {"Logs": "f other log   ", "Connect": "c copy   "}.get(PAGES[page][0], "") + "space freeze   q close, Pyroclast goes on"
    body = PAGES[page][1](w, h - 4)[:h - 4]
    return [fit(x, w) for x in out + body + [""] * (h - 4 - len(body)) + [c(TITLE, note, True) if note else c(DIM, keys)]]


class Screen:
    """The terminal, prepared for the picture and left as it was."""
    def __enter__(s):
        s.shown = []; s.size = None
        if WIN:
            s.k = C.WinDLL("kernel32"); s.k.GetStdHandle.restype = C.c_void_p; s.out = C.c_void_p(s.k.GetStdHandle(-11)); s.mode = C.c_uint32(); s.page = s.k.GetConsoleOutputCP()
            s.k.GetConsoleMode(s.out, C.byref(s.mode)); s.k.SetConsoleMode(s.out, s.mode.value | 5); s.k.SetConsoleOutputCP(65001)
        else: s.before = m.termios.tcgetattr(0); m.tty.setcbreak(0); m.signal.signal(m.signal.SIGTERM, lambda *_: sys.exit())
        s.send("\x1b[?1049h\x1b[?25l"); return s

    def __exit__(s, *_):
        s.send("\x1b[0m\x1b[?25h\x1b[?1049l")
        if WIN: s.k.SetConsoleMode(s.out, s.mode); s.k.SetConsoleOutputCP(s.page)
        else: m.termios.tcsetattr(0, m.termios.TCSADRAIN, s.before)

    def send(s, text): sys.stdout.buffer.write(text.encode("utf8", "replace")); sys.stdout.buffer.flush()

    def paint(s, make):
        """Only the lines that changed are sent."""
        size = os.get_terminal_size(1); w, h = size
        if size != s.size: s.size = size; s.shown = []; s.send(BACK + "\x1b[2J")
        lines = make(w, h) if w >= SMALL[0] and h >= SMALL[1] else [fit(x, w) for x in (f"Too small: {w} x {h} characters.", f"It needs {SMALL[0]} x {SMALL[1]}.", "Q closes it.")][:h]
        new = "".join(f"\x1b[{i + 1};1H" + BACK + l.replace("\x1b[0m", BACK) for i, l in enumerate(lines) if i >= len(s.shown) or s.shown[i] != l); s.shown = lines
        if new: s.send("\x1b[?2026h" + new + "\x1b[?2026l")


def main():
    a = sys.argv[1:]
    if "-h" in a or "--help" in a: return print(__doc__)
    X.port = option(a, "--port", None)
    if a and (len(a) != 2 or not (X.port or "").isdigit()): sys.exit("usage: python tools/tui.py [--port 9931]")
    if not (sys.stdin.isatty() and sys.stdout.isatty()): sys.exit("The terminal UI needs a terminal.")
    if X.port: X.url = m.URL = f"http://127.0.0.1:{X.port}"
    for f in (m.watch_server, m.watch_engine, m.watch_logs, m.watch_pc, sample): threading.Thread(target=f, daemon=True).start()
    page, frozen, bad, note = 0, False, 0, ""
    with Screen() as s:
        while True:
            if X.note != note: note = X.note; X.noted = time.time()
            try:
                if not frozen or os.get_terminal_size(1) != s.size: s.paint(lambda w, h: frame(page, w, h, frozen))
                bad = 0
            except (TypeError, ValueError, KeyError, IndexError, ZeroDivisionError, AttributeError, RuntimeError):  # the engine changed while the picture was made: the next one is right
                bad += 1
                if bad > 20: raise
            end = time.time() + .2
            while time.time() < end:
                if k := m.pressed():
                    if k == "q": return
                    if k == " ":
                        frozen = not frozen
                        if frozen: s.paint(lambda w, h: frame(page, w, h, True))
                    elif k in ("left", "right"): page = (page + (1 if k == "right" else -1)) % len(PAGES); frozen = False
                    elif k in "12345" and len(k) == 1: page = int(k) - 1; frozen = False
                    elif PAGES[page][2]: PAGES[page][2](k); frozen = False
                    break
                time.sleep(.02)


if __name__ == "__main__":
    try: main()
    except KeyboardInterrupt: pass
