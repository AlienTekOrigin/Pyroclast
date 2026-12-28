"""Pyroclast's dashboard: a GTK window, and the same picture for web browsers on the port after the engine's (7879).

The terminal view uses the same server watcher. The browser view only shows: it cannot change or restart anything.
It is a process of its own (dashboard.py --web), so it stays when the window is closed, and it ends with the engine.
PYROCLAST_WEB=0 switches it off.
"""
import glob
import json
import math
import os
import re
import subprocess
import sys
import textwrap
import threading
import time
import urllib.parse
import urllib.request
import webbrowser
import zlib
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cairo
import gi
import psutil
gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
from gi.repository import Gdk, GdkPixbuf, GLib, Gtk

MARGIN = 30
# What each arrangement was drawn for, fullest first; within a group the one that comes out larger is taken.
FULL = 700, 1064
ARRANGEMENTS = (
    (("tall", *FULL), ("wide", 1340, 720)),          # rates, experts and the pages with requests, hardware, logs
    (("stack", 640, 680), ("beside", 1080, 430)),    # rates and experts
    (("rates", 480, 320),),                          # rates with their charts
    (("small", 330, 140), ("narrow", 190, 250)),     # rates and context, side by side or below each other
    (("bare", 170, 84),),                           # nothing but the two figures
)
SMALLEST = .8  # text below this scale is hard to read: rather show less


def arrange(w, h):
    """(arrangement, scale) for a window: as much as stays readable, and the token rates in any case."""
    for group in ARRANGEMENTS:
        scale, kind = max((min(w/wide, h/high), kind) for kind, wide, high in group)
        if scale >= SMALLEST:
            break
    return kind, scale
BG, LINE, INK, SUB, DIM = "000000", "273034", "cfd4d3", "a3abae", "7d868b"
ORANGE, AMBER = "bf7350", "c9a06a"
DECODE = "a8623f"  # the large figure and its chart: the softest orange, because it covers the most
# Cold to hot, the seven hexagons of the Basalt card: two slates, brown, rust, two oranges, amber. Muted to be easy on the eyes.
RAMP = tuple((i / 6, tuple(bytes.fromhex(c))) for i, c in enumerate(
    ("20282c", "2c363b", "46382f", "744733", "9f5f40", "b97650", "c9a06a")))


class NoLowRam:
    """For an engine without the low RAM mode: the same questions, always answered with "off"."""
    ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.realpath(__file__)), ".."))
    asked, working, until, said, missing = None, False, 0, (None, ""), True

    def __init__(self, m):
        self.m, self.known = m, (None, [], "")

    def engine(self):
        pid = self.m.S.pid
        if pid is None:
            return {}, [], ""
        if self.known[0] != pid:
            try:
                process = psutil.Process(pid)
                self.known = pid, process.cmdline(), os.path.realpath(process.cwd())
            except (psutil.Error, OSError):
                return {}, [], ""
        return {}, self.known[1], self.known[2]

    def on(self):
        return 0

    def usable(self):
        return False

    def say(self, color, text):
        self.said, self.until = (color, text), time.time() + 12


def server_log(m):
    """The log this engine writes now: the file its launcher's tee appends to, wherever that is."""
    try:
        for process in psutil.Process(m.S.pid).parent().children():
            if process.name() == "tee" and os.path.isabs(process.cmdline()[-1]):
                return process.cmdline()[-1]
    except (psutil.Error, AttributeError, IndexError, TypeError, ValueError):
        pass
    return getattr(m, "SERVER_LOG", None) or os.path.join(m.LOGS, "server.log")


REQUEST = re.compile(r"^(\d\d):(\d\d):(\d\d)Z read (\d+) of (\d+) tokens in ([\d.]+) s.*?\| wrote (\d+) at ([\d.]+) tok/s"
                     r"(?:, [\d.]+ per pass)?(?:, (\d+)% of experts in VRAM)?(?:.*\| (\w+))?")


def logged_requests(text, now=None):
    """(requests since the last start, share of experts in VRAM), from the engine's own lines in the log."""
    now, found, share = now or time.time(), [], None
    for line in text[text.rfind("===== launch"):].splitlines() if "===== launch" in text else text.splitlines():
        x = REQUEST.match(line)
        if not x:
            continue
        new, whole, wrote, rate = int(x[4]), int(x[5]), int(x[7]), float(x[8])
        # The log has only the time of day, in UTC: the latest such moment that is not in the future.
        clock = int(x[1]) * 3600 + int(x[2]) * 60 + int(x[3])
        at = now - (now - clock + 60) % 86400 + 60
        found.append({"id": len(found) + 1, "time": at, "finish": x[10] or "—", "timings": {
            "prompt_n": new, "cache_n": max(0, whole - new), "prompt_ms": float(x[6]) * 1000,
            "prompt_per_second": new / float(x[6]) if float(x[6]) else 0,
            "predicted_n": wrote, "predicted_per_second": rate, "predicted_ms": wrote / rate * 1000 if rate else 0}})
        if x[9]:
            share = int(x[9]) / 100
    return found, share


def ramp(t):
    t = min(1, max(0, t))
    for (lo, a), (hi, b) in zip(RAMP, RAMP[1:]):
        if t <= hi:
            return "%02x%02x%02x" % tuple(round(p + (q - p) * (t - lo) / (hi - lo)) for p, q in zip(a, b))


def comb(count, width, height):
    """Columns and cell width of the largest honeycomb of count cells that fits."""
    columns = 8
    while True:
        cell = width / (columns + .5)
        if (math.ceil(count / columns) - 1) * cell * .866 + cell * 1.155 <= height:
            return columns, cell
        columns += 1


PAGE = "http://127.0.0.1:8090"


def switch_tip(view, x, y):
    """What the hover card says: (title, explanation, [(option, effect, current)], footer), or None."""
    low = view.m.LOW
    if low.asked is not None or getattr(low, "missing", False):
        return None
    x, y = x/view.scale, y/view.scale
    def inside(name):
        left, top, width, height = view.boxes.get(name, (0, 0, -1, -1))
        return left <= x <= left+width and top <= y <= top+height
    if inside("switch") or (inside("change") and low.on()):
        on = low.on()
        rows = [("Off", "every expert keeps a copy in RAM", not on)]
        rows += [(low.label(n), f"frees about {n * low.EACH:.1f} GiB of RAM", n == on) for n in low.AMOUNTS]
        return ("Low RAM mode",
                "Frees system RAM by keeping the busiest experts in graphics memory only, without a second copy in RAM. "
                "Changing it restarts the engine and clears the context.", rows,
                "Throughput: the fewer experts fit in VRAM, the lower the tok/s, because the rest are served from slower "
                "system RAM. This mode does not lower that number, but the experts it pins cannot be swapped out, "
                "so higher amounts leave less room for others.")
    return None


def tip_card(title, why, rows, footer):
    def label(text, color, bold=False, wrap=True):
        out = Gtk.Label(xalign=0)
        text = GLib.markup_escape_text(text)
        out.set_markup(f'<span foreground="#{color}">' + (f"<b>{text}</b>" if bold else text) + "</span>")
        if wrap:
            out.set_line_wrap(True)
            out.set_width_chars(58)
            out.set_max_width_chars(58)
        return out
    card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=9, margin=8)
    card.add(label(title, INK, True))
    card.add(label(why, SUB))
    grid = Gtk.Grid(column_spacing=22, row_spacing=4)
    for i, (name, effect, current) in enumerate(rows):
        grid.attach(label(("● " if current else "○ ") + name, AMBER if current else INK, current, False), 0, i, 1, 1)
        grid.attach(label(effect + ("  (now)" if current else ""), AMBER if current else SUB, wrap=False), 1, i, 1, 1)
    card.add(grid)
    card.add(Gtk.Separator())
    card.add(label(footer, AMBER))
    card.show_all()
    return card


def web_page(m):
    """Opens the page in the browser that comes with the engine; starts it first if it does not run. Closing this window leaves it open."""
    def there():
        try:
            with urllib.request.urlopen(PAGE + "/api/state", timeout=2) as r:
                return json.loads(r.read()).get("ui") == "pyroclast"
        except (OSError, ValueError, AttributeError):
            return False
    try:
        if not there():
            exe = os.path.join(m.LOW.ROOT, "target", "release", "pyroclast")
            env = {k: v for k, v in os.environ.items() if not k.startswith("PYROCLAST_") or k == "PYROCLAST_ROCM"}
            line = m.LOW.engine()[1]  # a restart from the page keeps the address the server listens on
            if "--bind" in line[:-1]:
                env["PYROCLAST_BIND"] = line[line.index("--bind") + 1]
            # --aside: it ends by itself when no model runs and nobody has had it open for ten minutes
            subprocess.Popen([exe, "ui", "--aside", "on", "--browser", "off", "--engine-port", str(m.PORT)], cwd=m.LOW.ROOT, env=env, start_new_session=True,
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            for _ in range(40):
                time.sleep(.25)
                if there():
                    break
            else:
                return m.LOW.say(m.BAD, "The web page did not start. Port 8090 may be used by another program.")
        if not webbrowser.open(PAGE):
            m.LOW.say(m.WARN, f"No browser could be opened. The page is at {PAGE}")
    except OSError as error:
        m.LOW.say(m.BAD, f"The web page did not start: {error}")


def available():
    return sys.byteorder == "little" and Gtk.init_check()[0]


def duration(seconds):
    if seconds < 60:
        return f"{seconds:.1f} s"
    if seconds < 3600:
        return f"{int(seconds // 60)} min {int(seconds % 60)} s"
    return f"{int(seconds // 3600)} h {int(seconds % 3600 // 60)} min"


QUANT = re.compile(r"(?:^|[-_.])((?:UD-)?(?:I?Q\d\w*|(?:MX|NV)FP\d\w*|FP\d+|B?F16|F32))(?=[-.]|$)", re.I)


def model_files(path):
    """The weights behind --model: a file, all parts of a split file, or a folder. No drafter, no picture reader."""
    if os.path.isdir(path):
        found = glob.glob(os.path.join(glob.escape(path), "*.gguf"))
        return sorted(f for f in found if not re.match(r"(mmproj|mtp|dflash)|.*-(mmproj|dflash)\.", os.path.basename(f), re.I))
    part = re.search(r"-\d{5}(-of-\d{5}\.gguf)$", path)
    return sorted(glob.glob(glob.escape(path[:part.start()]) + "-[0-9]*" + part[1])) if part else [path]


def describe_engine(line, folder, model):
    """(model name, "quant · size", engine) for the header and footer, from the running engine's command."""
    def option(name):
        return line[line.index(name) + 1] if name in line[:-1] else ""
    files = model_files(option("--model")) if option("--model") else []
    name = re.sub(r"-\d{5}-of-\d{5}$|\.gguf$", "", re.sub(r"\.gguf$", "", os.path.basename(files[0]))) if files else model
    quant = QUANT.search(name)
    try:
        size = sum(os.path.getsize(f) for f in files)
    except OSError:
        size = 0
    facts = " · ".join(([quant[1]] if quant else []) + ([f"{size / 1e9:.1f} GB"] if size else []))
    if quant:
        name = re.sub(r"-[\d.]+bpw", "", name[:quant.start()])
    if "nemochonk" in name.lower():
        name = "NemoChonk 95B"
    engine = os.path.basename(folder) or "Pyroclast"
    try:
        with open(os.path.join(folder, "Cargo.toml"), encoding="utf8") as f:
            engine += " " + re.search(r'^version\s*=\s*"([^"]+)"', f.read(), re.M)[1]
    except (OSError, TypeError):
        pass
    gpus = len([g for g in option("--gpu").split(",") if g])
    if gpus:
        engine += f" · {gpus} GPU" + ("s" if gpus > 1 else "")
    return name, facts, engine


def hardware(m):
    cards = []
    for path in sorted(glob.glob("/sys/class/drm/card*/device")):
        card = m.LinuxCard()
        card.card = path
        size = card.number(path, "mem_info_vram_total")
        if not size or size < 4 * m.GIB:
            continue
        used = card.number(path, "mem_info_vram_used") or 0
        sensors = card.sensors()
        # AMDGPU reports controller activity separately from VRAM allocation.
        busy = card.number(path, "mem_busy_percent")
        if busy is not None and 0 <= busy <= 100:
            sensors["memory_busy"] = busy
        for hw in glob.glob(path + "/hwmon/hwmon*"):
            clock = card.number(hw, "freq2_input")
            if clock and card.text(hw + "/freq2_label") == "mclk":
                sensors["mclk"] = clock // 1000000
        speed = card.text(path + "/current_link_speed").split()
        width = card.number(path, "current_link_width")
        if speed and width:
            sensors["link"] = f"{speed[0]} GT/s x{width}"
        cards.append((os.path.basename(os.path.realpath(path)), used / m.GIB, size / m.GIB, sensors))
    return cards


SLOT_COLORS = {"writing": ORANGE, "reading": AMBER, "waiting": DIM}  # a free one has the colour of a line


class Dashboard:
    def __init__(self, m):
        if not hasattr(m, "LOW"):
            m.LOW = NoLowRam(m)
        self.m, self.s = m, m.S
        self.web = False  # drawn for a browser, which only looks on
        self.mapped = True  # whether the engine reports its experts (/monitor); the developer's own does not
        self.live = None
        self.tab = 0
        self.buttons, self.boxes = [], {}
        self.pointer = (-1, -1)
        self.scale, self.size = 1, FULL
        self.known = None  # tokens of the prompt that are read, and all of it
        self.snapshot, self.cards, self.logs = {}, [], []
        self.pid = None
        self.described = (None, ("", "", "Pyroclast"))
        self.active_samples = {}
        self.reset()

    def reset(self):
        self.previous = None
        self.heat = []
        self.split = None
        self.history = []
        self.series = [deque(maxlen=150), deque(maxlen=150)]
        self.peak = [0, 0]
        self.last_sample = 0
        self.served = 0
        self.reading = None

    def poll(self):
        slow = 0
        while True:
            try:
                if self.s.ready:
                    self.look()
                if time.monotonic() >= slow:
                    slow = time.monotonic() + (.5 if self.tab == 2 else 1)
                    cards = hardware(self.m)
                    for pci, _, _, sensors in cards:
                        samples = self.active_samples.setdefault(pci, deque(maxlen=30))
                        if self.s.active and "load" in sensors and "memory_busy" in sensors:
                            samples.append((sensors["load"], sensors["memory_busy"]))
                        if samples:
                            sensors["means"] = " / ".join(f"{sum(v)/len(v):.0f}%" for v in zip(*samples))
                    self.cards = cards
                    path = server_log(self.m)
                    with open(path, "rb") as log:
                        log.seek(max(0, os.fstat(log.fileno()).st_size - 8192))
                        self.logs = log.read().decode(errors="replace").strip().splitlines()[-40:]
            except (OSError, ValueError):
                pass
            time.sleep(.2 if self.s.active else .6)

    def look(self):
        """What the engine reports about its experts and requests."""
        data = json.loads(self.m.get("/monitor", timeout=1))
        self.mapped = "cells" in data
        if self.mapped:
            self.snapshot = data
            return
        stats = json.loads(self.m.get("/stats", timeout=1))
        at = stats.get("prompt")  # tokens known, all, known from before, milliseconds so far
        self.live = {"equivalent_tokens": max(0, at[0]-at[2]), "total": max(0, at[1]-at[2]), "seconds": at[3]/1000} if at else None
        if at:
            self.known = at[0], at[1]
        elif not stats.get("active"):
            self.known = None
        try:
            with open(server_log(self.m), "rb") as log:
                log.seek(max(0, os.fstat(log.fileno()).st_size - 2**18))
                found, share = logged_requests(log.read().decode(errors="replace"))
        except OSError:
            found, share = [], None
        last = stats.get("last")
        if last and last.get("predicted_n") is not None:
            if found and found[-1]["timings"]["predicted_n"] == last["predicted_n"]:
                found[-1]["timings"] = last
            elif not found:
                found = [{"id": 1, "time": time.time(), "finish": "—", "timings": last}]
        self.snapshot = {"history": found, "served": len(found), "share": share}

    def sample(self):
        if self.pid != self.s.pid:
            self.pid = self.s.pid
            self.reset()
            self.snapshot, self.live, self.known = {}, None, None
        data = self.snapshot
        if not self.mapped:
            self.history, self.served = data.get("history", []), data.get("served", 0)
            for row in self.history:
                for k, key in enumerate(("predicted_per_second", "prompt_per_second")):
                    self.peak[k] = max(self.peak[k], row["timings"][key])
            self.split = 1 - data["share"] if data.get("share") is not None else None
        elif data is not self.previous and data.get("cells"):
            self.history, self.served = data["history"], data["served"]
            for row in self.history:
                t = row["timings"]
                for k, key in enumerate(("predicted_per_second", "prompt_per_second")):
                    self.peak[k] = max(self.peak[k], t[key])
            # Counters are monotonic. Never animate the baseline on attachment.
            cells = data["cells"]
            if len(self.heat) != len(cells):
                self.heat = [0.] * len(cells)
            if self.previous:
                diff = [max(0, a - b) for a, b in zip(cells, self.previous["cells"])]
                total = sum(diff)
                if total:
                    self.split = min(1, max(0, (data["ram"] - self.previous["ram"]) / total))
                    # Normalize against this interval's mean, so busy cells stand
                    # out even on a large prefill where most experts participate.
                    mean = total / len(diff)
                    self.heat = [max(h, min(1., .035 + .15 * (n / mean)**2.6) if n else 0)
                                 for h, n in zip(self.heat, diff)]
            elif sum(cells):
                self.split = data["ram"] / sum(cells)
            self.previous = data
        last = self.history[-1]["timings"] if self.history else {}
        pp = self.prompt = (getattr(self.s, "prefill", None) if self.mapped else self.live if self.s.state == "reading" else None)
        if pp:
            self.reading = pp
        elif self.s.state != "writing":
            self.reading = None
        self.decode = self.s.speed() if self.s.state == "writing" else last.get("predicted_per_second")
        self.prefill = (self.reading["equivalent_tokens"] / max(.001, self.reading["seconds"]) if self.reading
                        else last.get("prompt_per_second"))
        if time.monotonic() - self.last_sample >= .4:
            self.series[0].append((self.decode or 0) if self.s.state == "writing" else 0)
            self.series[1].append((self.prefill or 0) if pp else 0)
            self.last_sample = time.monotonic()
        return last

    def color(self, hexcode, opacity=1):
        # Cairo ARGB32 on little endian stores BGRA. Swap channels here to
        # give GTK native RGBA bytes without a separate image conversion.
        r, g, b = bytes.fromhex(hexcode)
        self.c.set_source_rgba(b / 255, g / 255, r / 255, opacity)

    def text(self, x, y, value, size=14, color=INK, right=False, bold=False, mono=True):
        c = self.c
        c.select_font_face("DejaVu Sans Mono" if mono else "DejaVu Sans", 0, int(bold))
        c.set_font_size(size)
        self.color(color)
        message = str(value)
        if right:
            x -= c.text_extents(message).x_advance
        c.move_to(x, y)
        c.show_text(message)

    def rect(self, x, y, w, h, color):
        self.color(color)
        self.c.rectangle(x, y, w, h)
        self.c.fill()

    def number(self, x, y, value, size, width, color):
        """A headline figure: heavy, tightly set, and never wider than width."""
        if value == "—":
            self.text(x + size*.045, y - size*.12, value, min(40, size*.7), DIM)
            return
        c = self.c
        c.select_font_face("Nimbus Sans", 0, 1)
        c.set_font_size(size)
        steps = [c.text_extents(char).x_advance - size * .035 for char in value]
        if sum(steps) > width:
            return self.number(x, y, value, size * width / sum(steps) * .995, width, color)
        self.color(color)
        for char, step in zip(value, steps):
            c.move_to(x, y)
            c.show_text(char)
            x += step

    def hexagon(self, x, y, radius, color):
        c = self.c
        c.new_path()
        self.color(color)
        for dx, dy in ((0,-1),(.866,-.5),(.866,.5),(0,1),(-.866,.5),(-.866,-.5)):
            c.line_to(x + radius * dx, y + radius * dy)
        c.close_path()
        c.fill()

    def chart(self, x, y, w, h, values, color):
        """The last minute as a filled line; its highest value stands at the top right."""
        c, base = self.c, y + h
        high = max(values, default=0)
        top = max(1, high * 1.1)
        self.text(x + w, y + 10, f"{high:,.0f}" if high else "—", 12, DIM, True)
        self.rect(x, base, w, 1, LINE)
        step, tall = w / (values.maxlen - 1), h - 16
        c.move_to(x + w - step * max(0, len(values)-1), base - 2)
        for i, v in enumerate(values):
            c.line_to(x + w - step * (len(values)-1-i), base - 2 - v * tall / top)
        self.color(color)
        c.set_line_width(1.6)
        c.stroke_preserve()
        c.line_to(x + w, base)
        c.line_to(x + w - step * max(0, len(values)-1), base)
        c.close_path()
        self.color(color, .13)
        c.fill()

    def experts(self, x, y, w, h):
        self.text(x, y+16, "EXPERTS", 13, SUB, bold=True)
        for i, label in enumerate(("VRAM", "CPU · RAM")):
            left = x + (w * .516 if i else 0)
            self.hexagon(left + 5, y+33, 5.4, ORANGE if not i else "56636a")
            self.text(left + 18, y+38, label, 13, SUB)
            ratio = (self.split if i else 1 - self.split) if self.split is not None else None
            self.text(left, y+60, f"{ratio:.1%}" if ratio is not None else "—", 19, INK if i else AMBER, bold=True)
        group = self.snapshot.get("group", 32)
        count = math.ceil(self.s.experts / group) or 448
        columns, cell = comb(count, w, max(40, h - 74 - 26))
        hovered, hot = None, []
        for i in range(count):
            row, col = divmod(i, columns)
            cx, cy = x + (col + .5 + .5 * (row % 2)) * cell, y + 74 + cell * .58 + row * cell * .866
            heat = self.heat[i] if i < len(self.heat) else 0
            if heat > .025:
                self.heat[i] *= .86
            else:
                heat = 0
            if math.hypot(cx - self.pointer[0], cy - self.pointer[1]) < cell * .49:
                hovered = i
            t = heat**.9
            if t > .85:
                hot.append((cx, cy))
            self.hexagon(cx, cy, cell * .525, INK if i == hovered else ramp(t))
        for cx, cy in hot:  # the glow lies over the neighbours of a hot cell
            glow = cairo.RadialGradient(cx, cy, cell * .4, cx, cy, cell * 1.3)
            red, green, blue = bytes.fromhex(ORANGE)
            glow.add_color_stop_rgba(0, blue / 255, green / 255, red / 255, .08)
            glow.add_color_stop_rgba(1, blue / 255, green / 255, red / 255, 0)
            self.c.set_source(glow)
            self.c.arc(cx, cy, cell * 1.3, 0, 2 * math.pi)
            self.c.fill()
        # The legend follows the map, which may end above the bottom of its space.
        foot = min(y + h - 5, y + 74 + (math.ceil(count / columns) - 1) * cell * .866 + cell * 1.155 + 21)
        if not self.mapped:
            note = "This engine does not report which experts run. VRAM and CPU shares are of the last request."
            self.text(x, foot, self.fit(note, 11, w), 11, DIM, mono=False)
            return
        message = f"{group} experts per cell"
        if hovered is None:
            self.text(x+w-114, foot, "fewer", 12, DIM, True)
            for i in range(7):
                self.hexagon(x+w-102 + i * 10.5, foot - 4 + (3 if i % 2 else -3), 5.6, ramp(i / 6))
            self.text(x+w-29, foot, "more", 12, DIM)
        else:
            first = hovered * group
            message = f"Experts {first:,}–{first+group-1:,}"
            if self.previous and hovered < len(self.previous["cells"]):
                message += f"  ·  {self.previous['cells'][hovered]:,} routes"
        self.text(x, foot, message, 13, DIM)

    def rows(self, x, y, width, items):
        for label, value in items:
            self.text(x, y, label, 13, SUB, mono=False)
            self.text(x + width, y, value, 14, right=True)
            y += 22

    def fit(self, value, size, width):
        """value, shortened with an ellipsis if it is wider than width in the sans font."""
        self.c.select_font_face("DejaVu Sans", 0, 0)
        self.c.set_font_size(size)
        if self.c.text_extents(value).x_advance <= width:
            return value
        while value and self.c.text_extents(value + "…").x_advance > width:
            value = value[:-1]
        return value + "…"

    def wide(self, value, size, bold=False, mono=True):
        self.c.select_font_face("DejaVu Sans Mono" if mono else "DejaVu Sans", 0, int(bold))
        self.c.set_font_size(size)
        return self.c.text_extents(value).x_advance

    def waiting(self):
        return getattr(self.s, "queued", max(0, self.s.active - 1))

    def busy(self):
        """How many chats are being answered now."""
        if max(1, getattr(self.s, "slots", 1)) == 1:
            return int(self.s.active > 0)
        return sum(a["state"] != "idle" for a in getattr(self.s, "agents", []))

    def slot_page(self, x, y, w, status):
        """What each slot is doing: a line with its state, how far it is or how fast it writes, and its numbers."""
        f, s = self.text, self.s
        agents = getattr(s, "agents", [])
        f(x, y+22, "CHATS AT ONCE", 13, SUB, bold=True)
        waiting = self.waiting()
        f(x+w, y+22, f"{self.busy()} of {len(agents)} busy" + (f" · {waiting} waiting" if waiting else ""), 13, INK, True)
        speeds = {a["slot"]: s.agent_speed(a["slot"]) if hasattr(s, "agent_speed") else 0 for a in agents}
        top = max([40, *speeds.values()])
        y += 46
        step = 24 if len(agents) <= 8 else 20
        for a in agents:
            state, speed, prompt = a["state"], speeds[a["slot"]], max(1, a["prompt"])
            color = SLOT_COLORS.get(state, LINE)
            self.pill(x, y-9, 9, 9, color)
            f(x+18, y, f"Slot {a['slot']}", 13, SUB if state == "idle" else INK, mono=False)
            f(x+72, y, {"idle": "free", "waiting": "paused"}.get(state, state), 13, DIM if state == "idle" else color, mono=False)
            if state == "writing":
                said, share = f"{speed:,.0f} tok/s · {a['written']:,} written", speed / top
            elif state == "reading":
                share = min(1, a["read"] / prompt)
                said = f"{share:.0%} of {a['prompt']:,}"
            elif state == "waiting":
                said, share = "waits for room on the card", 0
            else:
                said, share = f"last answer {a['written']:,} tokens" if a["written"] else "not used yet", 0
            room = w - self.wide(said, 13)
            f(x+w, y, said, 13, DIM if state == "idle" else INK, True)
            if state in ("writing", "reading") and room - 142 >= 30:  # the bar stands between the state and the numbers
                self.pill(x+130, y-7, room-142, 5, LINE)
                if share > 0:
                    self.pill(x+130, y-7, max(5, (room-142)*share), 5, color)
            y += step

    def requests(self, x, y, w, h, t):
        f, right = self.text, x + w
        half, second = w * .469, x + w * .516
        f(x, y+22, "QUEUE", 13, SUB, bold=True)
        waiting = self.waiting()
        f(right, y+22, f"{waiting} waiting" if waiting else "no request is waiting", 13, DIM, True)
        f(x, y+50, "RECENT REQUESTS", 13, SUB, bold=True)
        columns = tuple(x + w * part for part in (0, .169, .3, .61, .781, 1))
        for at, label, last in zip(columns, ("Time","ID","Finish","Output","Tok/s","Duration"), (0,0,0,1,1,1)):
            f(at, y+72, label, 12, DIM, bool(last))
        below = h >= 250  # room for the two blocks under the list
        for i, row in enumerate(reversed(self.history[-max(1, int((h - 78 - (134 if below else 0)) // 22)):])):
            a, line = row["timings"], y + 95 + 22 * i
            self.rect(x, line-16, w, 1, LINE)
            cells = (time.strftime("%H:%M:%S", time.localtime(row["time"])), f"r_{row['id']}", row["finish"],
                     f"{a['predicted_n']:,}", f"{a['predicted_per_second']:.1f}",
                     f"{(a['prompt_ms']+a['predicted_ms'])/1000:.1f} s")
            for k, (at, value) in enumerate(zip(columns, cells)):
                f(at, line, value, 13, AMBER if k in (1, 2) else INK, k > 2)
        if not t:
            f(x, y+100, "Waiting for the first request", 13, DIM)
        if not below:
            return
        y += h - 118
        f(x, y+8, "TOKENS PER REQUEST", 13, SUB, bold=True)
        for at, label, color in ((x, "Prompt read", "565e63"), (x+110, "Generated", ORANGE)):
            self.rect(at, y+19, 8, 8, color)
            f(at+15, y+27, label, 12, SUB, mono=False)
        recent = [r["timings"] for r in self.history[-max(12, int(half // 25)):]]
        top = max([r["prompt_n"]+r["predicted_n"] for r in recent] + [1])
        if recent:
            f(x+half, y+27, f"{top:,}", 12, DIM, True)
        self.rect(x, y+102, half, 1, LINE)
        step = half / max(12, int(half // 25))
        for i, a in enumerate(recent):
            tall = 64 * a["prompt_n"] / top
            made = max(1, 64 * a["predicted_n"] / top)
            self.rect(x + step * i, y+102-tall, step*.68, tall, "565e63")
            self.rect(x + step * i, y+102-tall-made, step*.68, made, ORANGE)
        f(second, y+8, "LAST REQUEST", 13, SUB, bold=True)
        if t:
            cache = t["cache_n"] / max(1,t["cache_n"]+t["prompt_n"])
            self.rows(second, y+33, right-second, [
                ("Prompt", f"{t['prompt_n']:,} in {t['prompt_ms']/1000:.2f} s"),
                ("Prefix cache hit", f"{cache:.1%}"),
                ("Decode", f"{t['predicted_per_second']:.1f} tok/s"),
                ("Draft accepted", f"{t['draft_n_accepted']:,} / {t['draft_n']:,}" if "draft_n" in t else "—")])
        else:
            f(second, y+33, "—", 13, DIM)

    def hardware_page(self, x, y, w, h):
        half, second = w * .469, x + w * .516
        for i,(pci,used,size,sensors) in enumerate(self.cards[:2]):
            left, wide = (second, x+w-second) if i else (x, half)
            self.text(left,y+26,f"GPU {i}   {pci}",14,AMBER)
            busy = sensors.get("memory_busy")
            self.rows(left,y+54,wide,[
                ("VRAM used",f"{used:.1f} / {size:.1f} GiB"),
                ("GPU load",f"{sensors.get('load','—')} %"),
                ("Memory controller",f"{busy}%" if busy is not None else "N/A")])
            self.rect(left,y+110,wide,5,LINE)
            if busy is not None:
                self.rect(left,y+110,wide*busy/100,5,ORANGE)
            self.rows(left,y+140,wide,[
                ("Junction",f"{sensors.get('hot','—')} °C"),
                ("Power",f"{sensors.get('power','—')} W"),
                ("Core / VRAM",f"{sensors.get('clock','—')} / {sensors.get('mclk','—')} MHz"),
                ("PCIe link",sensors.get("link","—")),
                ("Active GPU / memory",sensors.get("means","—"))])
        if self.s.ram:
            self.rect(x,y+246,w,1,LINE)
            self.rows(x,y+270,half,[("CPU",f"{self.s.cpu:.1f} %")])
            self.rows(second,y+270,x+w-second,[("RAM",f"{self.s.ram.percent:.1f} %")])
        self.text(x,y+304,"Active: last 30 samples during requests. Memory % is activity, not GB/s.",12,DIM)

    def totals(self, x, y, w, h):
        m, half, second = self.s.m, w * .469, x + w * .516
        pp, tg = m.get("prompt_tokens_total",0), m.get("tokens_predicted_total",0)
        read, write = m.get("prompt_seconds_total",0), m.get("tokens_predicted_seconds_total",0)
        self.text(x, y+26, "SINCE THE SERVER STARTED", 13, SUB, bold=True)
        self.rows(x, y+54, half, [
            ("Requests served",f"{self.served:,}"), ("Tokens written",f"{tg:,.0f}"),
            ("Prompt tokens",f"{pp:,.0f}"), ("Reused from cache",f"{m.get('prompt_tokens_cached_total',0):,.0f}"),
            ("Time reading",duration(read)), ("Time generating",duration(write)),
            ("Average decode",f"{tg/write:,.1f} tok/s" if write else "—"),
            ("Average prefill",f"{pp/read:,.0f} tok/s" if read else "—"),
            ("Uptime",duration(time.time()-self.s.seen))])
        self.text(second, y+26, "BEST IN RECENT REQUESTS", 13, SUB, bold=True)
        self.rows(second, y+54, x+w-second, [("Decode",f"{self.peak[0]:,.1f} tok/s"),("Prefill",f"{self.peak[1]:,.0f} tok/s")])

    def over(self, box):
        x, y, w, h = box
        return x <= self.pointer[0] <= x+w and y <= self.pointer[1] <= y+h

    def pill(self, x, y, w, h, color):
        c, r = self.c, h/2
        self.color(color)
        c.new_path()
        c.arc(x+r, y+r, r, math.pi/2, 3*math.pi/2)
        c.arc(x+w-r, y+r, r, -math.pi/2, math.pi/2)
        c.close_path()
        c.fill()

    def controls(self, y):
        """The low RAM switch and the button of the web page, with their text on the line y."""
        low, right = self.m.LOW, self.size[0] - MARGIN
        on, usable = low.on(), low.usable()
        if self.web:
            if not getattr(low, "missing", False):
                self.text(MARGIN, y, f"Low RAM mode · {on:,}" if on else "Low RAM mode · off", 14, SUB, mono=False)
            self.text(right, y, "View only", 13, DIM, True, mono=False)
            return
        # The switch turns the mode on or off. While it is on, the button beside it opens the list of amounts.
        switch, change, web = (24, y-21, 222, 30), (252, y-18, 72, 26), (right-84, y-18, 84, 26)
        if getattr(low, "missing", False):
            self.text(MARGIN, y, "Low RAM mode: experimental engine only", 13, DIM, mono=False)
        else:
            self.boxes = {"switch": switch, "change": change}
            self.buttons.append((switch, lambda: low.ask(off=True)))
            lit = usable and self.over(switch)
            self.text(78, y, f"Low RAM mode · {on:,}" if on else "Low RAM mode", 14, INK if lit else SUB if usable else DIM, mono=False)
            if on:
                self.buttons.append((change, low.ask))
                self.rect(*change, "3a4246" if usable and self.over(change) else LINE)
                self.text(261, y, "Change", 14, INK if usable else DIM, mono=False)
            self.pill(MARGIN, y-15, 38, 20, (ORANGE if usable else "8b4e2e") if on else "3a4246" if lit else LINE)
            self.pill(MARGIN + (20 if on else 2), y-13, 16, 16, INK if usable else DIM)
        self.buttons.append((web, lambda: threading.Thread(target=web_page, args=(self.m,), daemon=True).start()))
        self.rect(*web, "3a4246" if self.over(web) else LINE)
        self.text(web[0]+18, y, "Web UI", 14, INK, mono=False)
        self.text(web[0]-16, y, f"localhost:{self.m.PORT}", 13, DIM, True)

    def low_ram_dialog(self):
        low = self.m.LOW
        title, why, *text = low.question()
        choices = low.choices()
        self.color(BG, .78)
        self.c.rectangle(0, 0, *self.size)
        self.c.fill()
        w, h = 560, 300 + 32*len(choices) if choices else 236
        x, y = (self.size[0]-w)//2, (self.size[1]-h)//2
        self.rect(x-1, y-1, w+2, h+2, "56636a")
        self.rect(x, y, w, h, "12191b")
        self.text(x+28, y+44, title, 19, bold=True, mono=False)
        line = y + 78
        for row in textwrap.wrap(why, 68):
            self.text(x+28, line, row, 14, SUB, mono=False)
            line += 21
        self.buttons = []
        for n in choices:
            box, chosen = (x+22, line-8, w-44, 30), n == low.asked
            if chosen or self.over(box):
                self.rect(*box, "2a2320" if chosen else "1c2124")
            self.pill(x+34, line, 14, 14, ORANGE if chosen else "56636a")
            if not chosen:
                self.pill(x+36, line+2, 10, 10, "12191b")
            self.text(x+60, line+12, low.label(n), 14, INK if chosen else SUB, bold=chosen, mono=False)
            self.text(x+w-36, line+12, low.effect(n), 13, SUB if chosen else DIM, True, mono=False)
            self.buttons.append((box, lambda n=n: low.pick(n)))
            line += 32
        line += 22 if choices else 7
        for i, part in enumerate(text):
            for row in textwrap.wrap(part, 68):
                self.text(x+28, line, row, 14, AMBER if i == 1 else SUB, mono=False)
                line += 21
            line += 7
        cancel, restart = (x+w-362, y+h-56, 110, 34), (x+w-238, y+h-56, 210, 34)
        for box, label, color, ink in ((cancel, "Cancel", "3a4246" if self.over(cancel) else LINE, INK),
                                       (restart, "Apply and Restart Now", (LINE if low.asked == low.on() else AMBER if self.over(restart) else ORANGE), DIM if low.asked == low.on() else BG)):
            self.rect(*box, color)
            wide = 48 if label == "Cancel" else 178
            self.text(box[0]+(box[2]-wide)/2, box[1]+22, label, 14, ink, bold=label != "Cancel", mono=False)
        self.buttons += [(cancel, low.cancel), (restart, low.confirm)]

    def context(self, last):
        """(tokens in the context, whether that is live). The engine tells it while it works, or with the finished request."""
        if getattr(self.s, "context", None) is not None:
            return self.s.context, True
        if self.s.state == "reading" and self.live and not self.mapped:
            return self.known[0], True
        if self.s.state == "writing" and self.known and not self.mapped and max(1, getattr(self.s, "slots", 1)) == 1:
            return self.known[1] + max(0, self.s.total - self.s.first), True
        return (last["cache_n"] + last["prompt_n"] + last["predicted_n"] if last else None), False

    def context_bar(self, x, y, w, last, size=12, tall=5):
        """How full the context is: a bar with its numbers behind it, or only the share where that is too narrow."""
        used, live = self.context(last)
        whole = self.s.ctx
        if not whole:  # not known before the model is loaded
            self.pill(x, y - size * .36 - tall / 2, w, tall, LINE)
            return
        share = min(1, used / whole) if used is not None and whole else 0
        said = f"{share:.0%}" if used is not None else "—"
        note = "" if live or self.s.state not in ("reading", "writing") or used is None else " · last request"
        for text in (f"{used:,} / {whole:,} context · {said}{note}" if used is not None else f"— / {whole:,} context",
                     f"{used or 0:,} / {whole:,} · {said}", said):
            room = w - self.wide(text, size) - 12
            if room >= w * .4:
                break
        self.text(x + w, y, text, size, AMBER if share >= .8 else SUB, True)
        top = y - size * .36 - tall / 2
        self.pill(x, top, room, tall, LINE)
        if share:
            self.pill(x, top, max(tall, room * share), tall, AMBER if share >= .8 else ORANGE)

    def header(self, kind, last, status):
        """"full": two lines and the controls, "short": two lines, "mini": the model over a thin bar. Returns its height."""
        w, f = self.size[0], self.text
        right = w - (MARGIN if kind != "mini" else 14)
        model, facts, _ = self.described[1]
        model = model or "Loading model"
        if kind == "mini":
            f(14, 19, self.fit(model, 12, right - 14 - 84), 12, SUB, mono=False)
            f(right, 19, status, 12, AMBER, True, mono=False)
            self.context_bar(14, 36, right - 14, last, 11, 4)
            return 42
        for i in range(6):
            a = i * math.pi / 3
            self.hexagon(43 + 10*math.cos(a),27 + 10*math.sin(a),5,"33393c")
        self.hexagon(43,27,5,ORANGE)
        x = 68
        if kind == "full":
            f(68,35,"Pyroclast",22,bold=True,mono=False)
            self.rect(204,17,1,20,LINE)
            x = 222
        f(right,33,"●  "+status,14,AMBER,True,mono=False)
        room = right - self.wide("●  "+status, 14, mono=False) - 16 - x
        beside = self.wide(facts, 13) + 12 if facts else 0
        if room - beside < 110:
            facts, beside = "", 0
        model = self.fit(model, 15, room - beside)
        f(x,33,model,15,mono=False)
        f(x+12+self.wide(model, 15, mono=False),33,facts,13,SUB)
        self.context_bar(x, 56, right - x, last)
        if kind == "short":
            return 68
        self.controls(90)
        self.rect(0,110,w,1,LINE)
        return 110

    def rate(self, x, y, w, h, main, charts, last, status):
        """One token rate: its name, the figure as large as the space allows, a line about it and its chart."""
        f, c = self.text, self.c
        state, pp = self.s.state, self.prompt
        value = self.decode if main else self.prefill
        if main:
            label, note = "DECODE", "live" if state == "writing" else "last request"
        else:
            label, note = "PREFILL", "live estimate" if pp else "estimate" if self.reading else "last read"
        f(x,y+28,label,13,INK,bold=True)
        at = x + self.wide(label, 13, True) + 9
        if at + self.wide("tok/s", 13) <= x + w:
            f(at,y+28,"tok/s",13,DIM)
        at += self.wide("tok/s", 13) + 9
        if at + self.wide("· "+note, 13) <= x + w:
            f(at,y+28,"· "+note,13,DIM)
        # The figure takes what the label, the line below and the chart leave, up to what its width can hold.
        aside = charts and w > 2.4 * h  # low and wide: the chart stands beside the figure
        across = w * .42 if aside else w
        letters = int(across // self.wide("0", 13))
        explained = charts or h > 90 and letters >= 14
        zone = h * .3 if charts and not aside else h - 36 - (38 if explained else 10)
        full = max(18, min(zone * 1.33, across * .392))  # five digits fill the width; .75 of the size is their height
        size = full * (1 if main else .7 if charts else .82)
        base = y + 38 + size * .75
        shown = "—" if value is None else f"{value:,.1f}" if main else f"{value:,.0f}"
        self.number(x-size*.045, base, shown, size, across, DECODE if main else INK)
        line, color = "", DIM
        if main:
            slots = max(1, getattr(self.s, "slots", 1))
            line = f"{slots} chats at once · {self.busy()} busy" if slots > 1 else f"1 chat at a time · {status.lower()}"
            if slots > 1:  # a mark for each slot, in the colour of what it does
                agents, each = getattr(self.s, "agents", [])[:16], 14 if slots <= 8 else 8
                left = x + w - len(agents) * (each + 4) + 4
                if left > at + (self.wide("· "+note, 13) + 9 if at + self.wide("· "+note, 13) <= x + w else 0):
                    for i, a in enumerate(agents):
                        self.pill(left + i * (each + 4), y + 20, each, 7, SLOT_COLORS.get(a["state"], LINE))
            if self.waiting():
                line += f" · {self.waiting()} waiting"
        elif pp:
            line, color = f"{pp['equivalent_tokens']/max(1,pp['total']):.0%} of {pp['total']:,} new · {pp['seconds']:.1f} s", AMBER
        elif self.reading:
            line = f"{self.reading['total']:,} new · finalizing timing"
        elif last:
            cached = last["cache_n"]/max(1,last["prompt_n"]+last["cache_n"])
            line = f"{last['prompt_n']:,} in {last['prompt_ms']/1000:.2f} s · {cached:.1%} cached"
        base += 25 if main else 25 + size * .07  # the comma reaches below the line
        if explained:
            f(x,base,line if len(line) <= letters else line.split(" · ")[0][:letters],13,color)
        if charts:
            # Both charts start at the same height, below the larger figure.
            left, top = (x + across + 24, y + 20) if aside else (x, y + 38 + full * .75 + 37)
            self.chart(left, top, x + w - left, max(24, y+h-10-top), self.series[0 if main else 1], DECODE if main else INK)

    def rates(self, x, y, w, h, charts, last, status, stacked=False):
        if stacked:
            upper = h * .56
            self.rate(x, y, w, upper, True, charts, last, status)
            self.rate(x, y+upper, w, h-upper, False, charts, last, status)
        else:
            gap = min(30, w * .1)
            self.rate(x, y, (w-gap)/2, h, True, charts, last, status)
            self.rate(x+(w+gap)/2, y, (w-gap)/2, h, False, charts, last, status)

    def tabs(self, x, y, w, h, last, status):
        f, c = self.text, self.c
        self.rect(x,y+34,w,1,LINE)
        names = [f"Requests  {self.served}",f"Slots  {self.busy()}/{max(1, getattr(self.s, 'slots', 1))}",f"Hardware  {len(self.cards)} GPUs","Logs","Totals"]
        gap = 30
        if sum(self.wide(n, 14, True, False) for n in names) + 4*gap > w:
            names, gap = [n.split("  ")[0] for n in names], 22
        at = x
        for i,label in enumerate(names):
            f(at,y+21,label,14,INK if self.tab==i else SUB,mono=False,bold=self.tab==i)
            width = c.text_extents(label).x_advance
            self.buttons.append(((at-gap/2,y,width+gap,42), lambda i=i: setattr(self, "tab", i)))
            if self.tab==i:
                self.rect(at,y+33,width,2,ORANGE)
            at += width + gap
        y, h = y+34, h-34
        c.save()
        c.rectangle(x-2, y, w+4, h)
        c.clip()
        if self.tab==0:
            self.requests(x, y, w, h, last)
        elif self.tab==1:
            many = getattr(self.s, "agents", []) if max(1, getattr(self.s, "slots", 1)) > 1 else []
            if many:
                self.slot_page(x, y, w, status)
            down = 46 + len(many) * (24 if len(many) <= 8 else 20) if many else 0
            self.rows(x,y+26+down,w,[*([] if many else [("Chats at once","1"),("Slot 0",status)]),("Maximum context",f"{self.s.ctx:,} tokens"),("Waiting",self.waiting()),("Tokens generated",self.s.total)])
        elif self.tab==2:
            self.hardware_page(x, y, w, h)
        elif self.tab==3:
            letters = int(w // self.wide("0", 12))
            for i,line in enumerate(self.logs[-max(1, int((h-10)//22)):]):
                f(x,y+26+i*22,line[:letters],12,SUB)
        else:
            self.totals(x, y, w, h)
        c.restore()

    def footer(self, status):
        w, h = self.size
        f, low, engine = self.text, self.m.LOW, self.described[1][2]
        self.rect(0,h-30,w,1,LINE)
        f(MARGIN,h-11,engine,12,AMBER)
        after = MARGIN + self.wide(engine, 12) + 18
        room = max(0, int((w-MARGIN-after) / self.wide("0", 12)))
        if low.working:
            f(after,h-11,f"Restarting, low RAM mode {low.name(low.target)} · {time.time()-low.began:.0f} s"[:room],12,AMBER)
        elif time.time() < low.until:
            f(after,h-11,low.said[1][:room],12,AMBER)
        else:
            f(after,h-11,(self.logs[-1] if self.logs else status)[:room],12,DIM)

    def draw(self, w, h, dense=1):
        """The picture in w x h pixels; dense is how many of them a browser's screen has per unit of length."""
        surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
        self.c = c = cairo.Context(surface)
        self.color(BG)
        c.paint()
        kind, self.scale = arrange(w/dense, h/dense)
        self.scale *= dense
        asked = self.m.LOW.asked is not None
        if asked:  # the question needs its room even in a small window
            self.scale = min(self.scale, w/600, h/480)
        self.size = wide, high = w/self.scale, h/self.scale
        c.scale(self.scale, self.scale)
        self.buttons, self.boxes = [], {}
        last, state = self.sample(), self.s.state
        status = {"idle":"Ready","loading":"Loading","reading":"Prefill","writing":"Decoding","stopped":"Offline"}[state]
        _, line, folder = self.m.LOW.engine()
        if self.described[0] != (line, folder, self.s.model):
            self.described = (line, folder, self.s.model), describe_engine(line, folder, self.s.model)
        inner = wide - 2*MARGIN
        if kind == "bare":
            self.rates(8, -6, wide-16, high+2, False, last, status)
        elif kind in ("small", "narrow"):
            top = self.header("mini", last, status)
            self.rates(14, top-9, wide-28, high-top+9, False, last, status, kind == "narrow")
        elif kind == "rates":
            top = self.header("short", last, status)
            self.rates(MARGIN, top, inner, high-top, True, last, status, high > wide*1.25)
        else:
            top = self.header("full", last, status)
            space = high - 30 - top
            if kind == "tall":  # everything below each other; the list of requests profits most from more height
                spare = space - (FULL[1] - 140)
                first, second = 258 + spare*.3, 296 + spare*.3
                self.rates(MARGIN, top, inner, first, True, last, status)
                self.experts(MARGIN, top+first, inner, second)
                self.tabs(MARGIN, top+first+second, inner, space-first-second, last, status)
            elif kind == "wide":  # two columns: the rates over the experts, and the pages beside them
                left = (inner-40) * .52
                first = space * .48
                self.rates(MARGIN, top, left, first, True, last, status)
                self.experts(MARGIN, top+first, left, space-first-4)
                self.rect(MARGIN+left+20, top, 1, space, LINE)
                self.tabs(MARGIN+left+40, top+4, inner-left-40, space-4, last, status)
            elif kind == "stack":
                first = space * .49
                self.rates(MARGIN, top, inner, first, True, last, status)
                self.experts(MARGIN, top+first, inner, space-first-4)
            else:  # "beside"
                left = (inner-40) * .56
                self.rates(MARGIN, top, left, space, True, last, status)
                self.experts(MARGIN+left+40, top+8, inner-left-40, space-12)
            self.footer(status)
        if asked:
            self.low_ram_dialog()
        surface.flush()
        return GLib.Bytes.new(bytes(surface.get_data()))


WEB_PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pyroclast</title><link rel="icon" href="data:,">
<style>html,body{margin:0;height:100%;background:#000;overflow:hidden}img{position:fixed;left:0;top:0;width:100vw;height:100dvh}
p{position:fixed;left:0;right:0;bottom:0;margin:0;padding:10px;background:#12191b;color:#c9a06a;font:14px sans-serif;text-align:center}</style>
<img id="view" alt="Pyroclast dashboard"><p id="note" hidden>No connection. Trying again…</p>
<script>
const view = document.getElementById("view"), note = document.getElementById("note")
let tab = 0, x = -1, y = -1, click = 0, seen = "", timer = 0, busy = false, again = false
async function look() {
  clearTimeout(timer)
  if (busy) { again = true; return }
  if (document.hidden) return
  busy = true; again = false
  let wait = 2000
  const pressed = click; click = 0
  try {
    const q = new URLSearchParams({w: innerWidth, h: innerHeight, dense: devicePixelRatio, tab, x, y, click: pressed, seen})
    const r = await fetch("frame?" + q, {cache: "no-store", signal: AbortSignal.timeout(10000)})
    if (!r.ok) throw r.status
    if (r.status == 200) {
      const old = view.src
      view.src = URL.createObjectURL(await r.blob())
      await view.decode().catch(() => {})
      if (old) URL.revokeObjectURL(old)
    }
    seen = r.headers.get("X-Seen"); tab = +r.headers.get("X-Tab"); wait = +r.headers.get("X-Wait")
    document.body.style.cursor = r.headers.get("X-Hand") == "1" ? "pointer" : ""
    note.hidden = true
  } catch { note.hidden = false }
  busy = false
  timer = setTimeout(look, again ? 30 : wait)
}
addEventListener("pointermove", e => { x = e.clientX; y = e.clientY; look() })
addEventListener("pointerdown", e => { x = e.clientX; y = e.clientY; click = 1; look() })
document.addEventListener("pointerleave", () => { x = y = -1 })
addEventListener("resize", look); document.addEventListener("visibilitychange", look)
look()
</script></html>""".encode()


class WebView:
    """One picture of the engine for all browsers. What differs between them, size, page and pointer, comes with each request."""
    def __init__(self, m):
        self.view, self.lock = Dashboard(m), threading.Lock()
        self.view.web = True

    def tick(self):
        """Keeps the charts and the heat going at one pace, however many browsers look on."""
        while True:
            with self.lock:
                try:
                    self.view.sample()
                    self.view.heat = [h * .86 if h > .025 else 0. for h in self.view.heat]
                except (TypeError, ValueError, KeyError):  # the engine changed meanwhile: the next one is right
                    pass
            time.sleep(.125)

    def frame(self, w, h, dense, tab, x, y, click):
        """(PNG, page shown, whether the pointer is over a button, milliseconds until the next one)"""
        dense = min(3, max(1, dense))
        w, h = (round(min(3840, max(170, v)) * dense) for v in (w, h))
        if w * h > 9e6:  # more than a 4K screen: sharper than anyone sees, and slow to send
            less = math.sqrt(9e6 / (w * h))
            w, h, dense = int(w * less), int(h * less), dense * less
        x, y = x * dense, y * dense
        view = self.view
        with self.lock:
            view.tab = min(4, max(0, tab))
            view.pointer = -1, -1
            for _ in range(3):  # where the pointer is, and what a click opened, show only in the next drawing
                heat = list(view.heat)
                data = view.draw(w, h, dense)
                view.heat = heat
                at = x / view.scale, y / view.scale
                if at != view.pointer:
                    view.pointer = at
                    if x >= 0:
                        continue
                pressed = next((action for box, action in view.buttons if view.over(box)), None)
                if not (click and pressed):
                    break
                click = False
                pressed()
            tab, hand = view.tab, pressed is not None
            wait = 125 if view.s.active or max(view.heat, default=0) > .025 else 400
        picture = GdkPixbuf.Pixbuf.new_from_bytes(data, GdkPixbuf.Colorspace.RGB, True, 8, w, h, w*4)
        return picture.save_to_bufferv("png", ["compression"], ["2"])[1], tab, hand, wait


def web_handler(web):
    class Handler(BaseHTTPRequestHandler):
        protocol_version, timeout = "HTTP/1.1", 60

        def log_message(self, *_):
            pass

        def answer(self, status, kind="text/plain", body=b"", **more):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for name, value in more.items():
                self.send_header("X-" + name, str(value))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path, _, query = self.path.partition("?")
            try:
                if path == "/":
                    return self.answer(200, "text/html; charset=utf-8", WEB_PAGE)
                if path != "/frame":
                    return self.answer(404)
                asked = dict(urllib.parse.parse_qsl(query))
                try:
                    w, h, dense, tab, x, y = (float(asked[k]) for k in ("w", "h", "dense", "tab", "x", "y"))
                    if not all(map(math.isfinite, (w, h, dense, tab, x, y))):
                        raise ValueError
                except (KeyError, ValueError):
                    return self.answer(400)
                try:
                    png, tab, hand, wait = web.frame(w, h, dense, int(tab), x, y, asked.get("click") == "1")
                except (TypeError, ValueError, KeyError, AttributeError, ZeroDivisionError):  # the engine changed meanwhile
                    return self.answer(503)
                seen = f"{zlib.crc32(png):x}"
                same = seen == asked.get("seen")
                self.answer(204 if same else 200, "image/png", b"" if same else png, Seen=seen, Tab=tab, Hand=int(hand), Wait=wait)
            except OSError:  # the browser left
                self.close_connection = True
    return Handler


def listens_on(m):
    """The address the engine listens on, or None while it does not yet: the browser view is reachable from the same places."""
    try:
        process = psutil.Process(m.S.pid) if m.S.pid else None
        for c in (getattr(process, "net_connections", None) or process.connections)("tcp") if process else ():
            if c.status == psutil.CONN_LISTEN and c.laddr.port == m.PORT:
                return c.laddr.ip
    except psutil.Error:
        pass
    return None


def serve_web(m):
    """The browser view, until the engine is gone or that of another folder has taken over."""
    psutil.Process().nice(5)
    web, server, own = WebView(m), None, False
    for task in (m.watch_server, m.watch_engine, m.watch_pc, web.view.poll, web.tick):
        threading.Thread(target=task, daemon=True).start()
    began = None
    while not (m.S.gone and time.time() - m.S.gone > 30):
        folder = m.LOW.engine()[2]
        own = own or folder == m.LOW.ROOT
        if own and folder and folder != m.LOW.ROOT:
            return
        address = None if server else listens_on(m)
        if address:
            began = began or time.time()
            try:
                server = ThreadingHTTPServer((address, m.PORT + 1), web_handler(web))
                server.daemon_threads = True
                threading.Thread(target=server.serve_forever, daemon=True).start()
            except OSError:  # taken: by this view already, or for a moment still by that of the engine before
                if time.time() - began > 60:
                    return
        time.sleep(1)


def start_web():
    if os.environ.get("PYROCLAST_WEB") != "0":
        subprocess.Popen([sys.executable, os.path.abspath(__file__), "--web"], start_new_session=True,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def run(m):
    start_web()
    view = Dashboard(m)
    win = Gtk.Window(title="Pyroclast · Console")
    win.set_default_size(*FULL)
    win.set_size_request(170,90)
    layout = Gtk.Layout()
    image = Gtk.Image()
    layout.put(image,0,0)
    win.add(layout)
    win.connect("destroy",lambda *_: Gtk.main_quit())
    def key(_,event):
        if m.LOW.asked is not None:
            if event.keyval in (Gdk.KEY_Return,Gdk.KEY_KP_Enter):
                m.LOW.confirm()
            elif event.keyval in (Gdk.KEY_Up,Gdk.KEY_Down):
                m.LOW.move(1 if event.keyval == Gdk.KEY_Down else -1)
            elif event.keyval in (Gdk.KEY_q,Gdk.KEY_Escape):
                m.LOW.cancel()
            return True
        # Closing during a restart would lose the way back to the old mode.
        if event.keyval in (Gdk.KEY_q,Gdk.KEY_Escape) and not m.LOW.working:
            win.close()
        return False
    win.connect("key-press-event",key)
    shown = [None, None]  # GTK asks on every move: the same content must stay the same widget
    def tooltip(_, x, y, keyboard, tip):
        content = None if keyboard else switch_tip(view, x, y)
        if not content:
            return False
        if content != shown[0]:
            shown[:] = content, tip_card(*content)
        tip.set_custom(shown[1])
        return True
    css = Gtk.CssProvider()  # the card's light text needs a dark ground under any desktop theme
    css.load_from_data(b"tooltip, tooltip.background { background-color: #12191b; border: 1px solid #56636a; }")
    Gtk.StyleContext.add_provider_for_screen(Gdk.Screen.get_default(), css, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)
    layout.set_has_tooltip(True)
    layout.connect("query-tooltip", tooltip)
    def pointer(_,event):
        view.pointer = event.x/view.scale, event.y/view.scale
        if event.type != Gdk.EventType.BUTTON_PRESS:
            return
        for box,action in view.buttons:
            if view.over(box):
                action()
                return
    layout.add_events(Gdk.EventMask.BUTTON_PRESS_MASK | Gdk.EventMask.POINTER_MOTION_MASK)
    layout.connect("button-press-event",pointer)
    layout.connect("motion-notify-event",pointer)
    own = [False]
    def refresh():
        # All engines use one port. When the engine of another folder takes over, that one brings its own window.
        folder = m.LOW.engine()[2]
        if folder == m.LOW.ROOT:
            own[0] = True
        elif folder and own[0] and not m.LOW.working:
            win.close()
            return False
        if m.S.gone and time.time()-m.S.gone > 30 and not m.LOW.working:
            win.close()
            return False
        w,h = win.get_size()
        data = view.draw(w,h)
        image.set_from_pixbuf(GdkPixbuf.Pixbuf.new_from_bytes(data,GdkPixbuf.Colorspace.RGB,True,8,w,h,w*4))
        GLib.timeout_add(125 if m.S.active or m.LOW.asked is not None or max(view.heat, default=0) > .025 else 400,refresh)
        return False
    for task in (m.watch_server,m.watch_engine,m.watch_pc,view.poll):
        threading.Thread(target=task,daemon=True).start()
    win.show_all()
    GLib.timeout_add(125,refresh)
    Gtk.main()


if __name__ == "__main__":
    import monitor
    if "--web" in sys.argv:
        raise SystemExit(serve_web(monitor))
    if not available():
        raise SystemExit("Pyroclast dashboard needs GTK and a graphical display.")
    lock = monitor.only_one()
    if lock:
        run(monitor)
