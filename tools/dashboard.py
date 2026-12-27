"""Pyroclast's local GTK monitor. The terminal view uses the same server watcher."""
import glob
import json
import math
import os
import subprocess
import sys
import textwrap
import threading
import time
import urllib.request
import webbrowser
from collections import deque

import cairo
import gi
gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
from gi.repository import Gdk, GdkPixbuf, GLib, Gtk

W, H = 1340, 840
BG, LINE, INK, SUB, DIM = "0a0a0d", "26262c", "f5f5f7", "b6b6be", "888891"
RED = "ff2d2d"
# Cold to hot: charcoal, grey, white, then dark red up to RED. No pink between, so no red is brighter than RED.
RAMP = ((0, (22, 22, 27)), (.25, (68, 68, 77)), (.5, (205, 205, 210)), (.5, (112, 22, 26)), (1, (255, 45, 45)))


def ramp(t):
    t = min(1, max(0, t))
    for (lo, a), (hi, b) in zip(RAMP, RAMP[1:]):
        if t <= hi:
            return "%02x%02x%02x" % tuple(round(p + (q - p) * (t - lo) / (hi - lo)) for p, q in zip(a, b))


LOW_SWITCH = (712, 14, 216, 30)
LOW_CHANGE = (936, 16, 72, 26)
WEB = (1056, 16, 84, 26)
PAGE = "http://127.0.0.1:8090"


def switch_tip(view, x, y):
    """What the hover card says: (title, explanation, [(option, effect, current)], footer), or None."""
    low = view.m.LOW
    if low.asked is not None:
        return None
    x, y = ((v-o)/view.scale for v, o in zip((x,y), view.offset))
    def inside(box):
        left, top, width, height = box
        return left <= x <= left+width and top <= y <= top+height
    if inside(LOW_SWITCH) or (inside(LOW_CHANGE) and low.on()):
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
        grid.attach(label(("● " if current else "○ ") + name, RED if current else INK, current, False), 0, i, 1, 1)
        grid.attach(label(effect + ("  (now)" if current else ""), RED if current else SUB, wrap=False), 1, i, 1, 1)
    card.add(grid)
    card.add(Gtk.Separator())
    card.add(label(footer, RED))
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


class Dashboard:
    def __init__(self, m):
        self.m, self.s = m, m.S
        self.tab = 0
        self.targets = []
        self.buttons = []
        self.pointer = (-1, -1)
        self.scale, self.offset = 1, (0, 0)
        self.snapshot, self.cards, self.logs = {}, [], []
        self.pid = None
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
                    self.snapshot = json.loads(self.m.get("/monitor", timeout=1))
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
                    path = self.m.SERVER_LOG or os.path.join(self.m.LOGS, "server.log")
                    with open(path, "rb") as log:
                        log.seek(max(0, os.fstat(log.fileno()).st_size - 8192))
                        self.logs = log.read().decode(errors="replace").strip().splitlines()[-40:]
            except (OSError, ValueError):
                pass
            time.sleep(.2 if self.s.active else .6)

    def sample(self):
        if self.pid != self.s.pid:
            self.pid = self.s.pid
            self.reset()
        data = self.snapshot
        if data is not self.previous and data.get("cells"):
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
        pp = self.s.prefill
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

    def hexagon(self, x, y, radius, color):
        c = self.c
        c.new_path()
        self.color(color)
        for dx, dy in ((0,-1),(.866,-.5),(.866,.5),(0,1),(-.866,.5),(-.866,-.5)):
            c.line_to(x + radius * dx, y + radius * dy)
        c.close_path()
        c.fill()

    def chart(self, x, width, values):
        c = self.c
        high = max(values, default=0)
        top = max(1, high * 1.1)
        self.text(x + width, 268, f"{high:,.0f}" if high else "—", 12, DIM, True)
        self.rect(x, 438, width, 1, LINE)
        step = width / (values.maxlen - 1)
        c.move_to(x, 436)
        for i, v in enumerate(values):
            c.line_to(x + width - step * (len(values)-1-i), 436 - v * 163 / top)
        self.color(RED)
        c.set_line_width(1.6)
        c.stroke_preserve()
        c.line_to(x + width, 438)
        c.line_to(x, 438)
        c.close_path()
        self.color(RED, .14)
        c.fill()

    def heatmap(self):
        self.text(864, 97, "EXPERTS", 13, SUB, bold=True)
        for i, label in enumerate(("VRAM", "CPU · RAM")):
            x = 864 + i * 224
            self.rect(x, 117, 10, 10, DIM if i else RED)
            self.text(x + 18, 127, label, 13, SUB)
            ratio = (self.split if i else 1 - self.split) if self.split is not None else None
            self.text(x, 155, f"{ratio:.1%}" if ratio is not None else "—", 19, bold=True)
        group = self.snapshot.get("group", 32)
        count = math.ceil(self.s.experts / group) or 448
        # 440 by 212 is the room of the panel: 448 cells are square, Flash-Next's 768 are flatter.
        columns = 32
        cw = 440 / columns
        ch = min(cw, 212 / math.ceil(count / columns))
        px, py = self.pointer
        hovered, cells = None, []
        for i in range(count):
            row, col = divmod(i, columns)
            x, y = 864 + col * cw, 200 + row * ch
            h = self.heat[i] if i < len(self.heat) else 0
            if h > .025:
                self.heat[i] *= .86
            else:
                h = 0
            if x <= px < x + cw and y <= py < y + ch:
                hovered = i
            cells.append((x, y, h**.7))
        # The glow lies under all cells and shows in the gaps between them.
        for x, y, t in cells:
            if t > .6:
                for spread, opacity in ((3, .08), (1.5, .14)):
                    self.color(RED, opacity * (t - .6) / .4)
                    self.c.rectangle(x - spread, y - spread, cw + 2 * spread, ch + 2 * spread)
                    self.c.fill()
        for i, (x, y, t) in enumerate(cells):
            self.rect(x + .7, y + .7, cw - 1.4, ch - 1.4, INK if i == hovered else ramp(t))
        message = f"{group} experts per cell  ·  red = most routes"
        if hovered is not None:
            first = hovered * group
            message = f"Experts {first:,}–{first+group-1:,}"
            if self.previous and hovered < len(self.previous["cells"]):
                message += f"  ·  {self.previous['cells'][hovered]:,} routes"
        self.text(864, 435, message, 13, DIM)

    def rows(self, x, y, width, items):
        for label, value in items:
            self.text(x, y, label, 13, SUB, mono=False)
            self.text(x + width, y, value, 14, right=True)
            y += 24

    def requests(self, t):
        f = self.text
        f(36, 533, "QUEUE", 13, SUB, bold=True)
        waiting = max(0, self.s.active - 1)
        f(36, 555, f"{waiting} waiting" if waiting else "Queue empty · no request is waiting", 13, DIM)
        f(36, 591, "RECENT REQUESTS", 13, SUB, bold=True)
        for x, label in zip([36,131,204,334,425,510], ("Time","ID","Finish","Output","Tok/s","Duration")):
            f(x, 618, label, 12, DIM, x >= 334)
        for i, row in enumerate(reversed(self.history[-6:])):
            a, y = row["timings"], 645 + 27 * i
            self.rect(36, y-19, 475, 1, LINE)
            f(36, y, time.strftime("%H:%M:%S", time.localtime(row["time"])), 13)
            f(131, y, f"r_{row['id']}", 13, RED)
            f(204, y, row["finish"], 13, RED)
            f(334, y, f"{a['predicted_n']:,}", 13, right=True)
            f(425, y, f"{a['predicted_per_second']:.1f}", 13, right=True)
            f(510, y, f"{(a['prompt_ms']+a['predicted_ms'])/1000:.1f} s", 13, right=True)
        if not t:
            f(36, 650, "Waiting for the first request", 13, DIM)
        f(556, 533, "TOKENS PER REQUEST", 13, SUB, bold=True)
        for x, label, color in [(556, "Prompt read", "5c5c66"), (680,"Generated",RED)]:
            self.rect(x, 548, 8, 8, color)
            f(x+15, 556, label, 12, SUB, mono=False)
        recent = [r["timings"] for r in self.history[-12:]]
        top = max([r["prompt_n"]+r["predicted_n"] for r in recent] + [1])
        f(759, 581, f"{top:,}", 12, DIM, True)
        self.rect(556, 759, 205, 1, LINE)
        for i, a in enumerate(recent):
            x = 556 + 17 * i
            h = 168 * a["prompt_n"] / top
            g = max(1, 168 * a["predicted_n"] / top)
            self.rect(x, 759-h, 11, h, "5c5c66")
            self.rect(x, 759-h-g, 11, g, RED)
        f(556, 779, "Oldest", 12, DIM)
        f(760, 779, "Latest", 12, DIM, True)
        f(800, 533, "LAST REQUEST", 13, SUB, bold=True)
        if t:
            cache = t["cache_n"] / max(1,t["cache_n"]+t["prompt_n"])
            self.rows(800, 560, 228, [
                ("Prompt", f"{t['prompt_n']:,} in {t['prompt_ms']/1000:.2f} s"),
                ("Prefix cache hit", f"{cache:.1%}"),
                ("Decode", f"{t['predicted_per_second']:.1f} tok/s"),
                ("Draft accepted", f"{t['draft_n_accepted']:,} / {t['draft_n']:,}")])
        f(800, 683, "BEST IN RECENT REQUESTS", 13, SUB, bold=True)
        self.rows(800,711,228,[("Decode",f"{self.peak[0]:,.1f} tok/s"),("Prefill",f"{self.peak[1]:,.0f} tok/s")])
        f(1065, 533, "TOTALS", 13, SUB, bold=True)
        m = self.s.m
        pp, tg = m.get("prompt_tokens_total",0), m.get("tokens_predicted_total",0)
        read, write = m.get("prompt_seconds_total",0), m.get("tokens_predicted_seconds_total",0)
        self.rows(1065,560,239,[
            ("Requests served",f"{self.served:,}"), ("Tokens written",f"{tg:,.0f}"),
            ("Prompt tokens",f"{pp:,.0f}"), ("Reused from cache",f"{m.get('prompt_tokens_cached_total',0):,.0f}"),
            ("Time reading",duration(read)), ("Time generating",duration(write)),
            ("Average decode",f"{tg/write:,.1f} tok/s" if write else "—"),
            ("Average prefill",f"{pp/read:,.0f} tok/s" if read else "—"),
            ("Uptime",duration(time.time()-self.s.seen))])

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

    def low_ram_switch(self):
        low = self.m.LOW
        on, usable = low.on(), low.usable()
        # The switch turns the mode on or off. While it is on, the button beside it opens the list of amounts.
        switch, change = LOW_SWITCH, LOW_CHANGE
        self.buttons = [(switch, lambda: low.ask(off=True))]
        lit = usable and self.over(switch)
        self.text(872, 34, f"Low RAM mode · {on:,}" if on else "Low RAM mode", 14, INK if lit else SUB if usable else DIM, True, mono=False)
        if on:
            self.buttons.append((change, low.ask))
            hot = usable and self.over(change)
            self.rect(*change, "3a3a43" if hot else LINE)
            self.text(945, 34, "Change", 14, INK if usable else DIM, mono=False)
        self.buttons.append((WEB, lambda: threading.Thread(target=web_page, args=(self.m,), daemon=True).start()))
        self.rect(*WEB, "3a3a43" if self.over(WEB) else LINE)
        self.text(1098-24, 34, "Web UI", 14, INK, mono=False)
        self.pill(884, 19, 38, 20, (RED if usable else "7a1f22") if on else "3a3a43" if lit else LINE)
        self.pill(904 if on else 886, 21, 16, 16, INK if usable else DIM)

    def low_ram_dialog(self):
        low = self.m.LOW
        title, why, *text = low.question()
        choices = low.choices()
        self.color(BG, .78)
        self.c.rectangle(0, 0, W, H)
        self.c.fill()
        w, h = 560, 300 + 32*len(choices) if choices else 236
        x, y = 390, (H-h)//2
        self.rect(x-1, y-1, w+2, h+2, "5a5a64")
        self.rect(x, y, w, h, "15151a")
        self.text(x+28, y+44, title, 19, bold=True, mono=False)
        line = y + 78
        for row in textwrap.wrap(why, 68):
            self.text(x+28, line, row, 14, SUB, mono=False)
            line += 21
        self.buttons = []
        for n in choices:
            box, chosen = (x+22, line-8, w-44, 30), n == low.asked
            if chosen or self.over(box):
                self.rect(*box, "2c1618" if chosen else "1e1e25")
            self.pill(x+34, line, 14, 14, RED if chosen else "5a5a64")
            if not chosen:
                self.pill(x+36, line+2, 10, 10, "15151a")
            self.text(x+60, line+12, low.label(n), 14, INK if chosen else SUB, bold=chosen, mono=False)
            self.text(x+w-36, line+12, low.effect(n), 13, SUB if chosen else DIM, True, mono=False)
            self.buttons.append((box, lambda n=n: low.pick(n)))
            line += 32
        line += 22 if choices else 7
        for i, part in enumerate(text):
            for row in textwrap.wrap(part, 68):
                self.text(x+28, line, row, 14, RED if i == 1 else SUB, mono=False)
                line += 21
            line += 7
        cancel, restart = (x+w-362, y+h-56, 110, 34), (x+w-238, y+h-56, 210, 34)
        for box, label, color, ink in ((cancel, "Cancel", "3a3a43" if self.over(cancel) else LINE, INK),
                                       (restart, "Apply and Restart Now", (LINE if low.asked == low.on() else "c92226" if self.over(restart) else RED), DIM if low.asked == low.on() else BG)):
            self.rect(*box, color)
            wide = 48 if label == "Cancel" else 178
            self.text(box[0]+(box[2]-wide)/2, box[1]+22, label, 14, ink, bold=label != "Cancel", mono=False)
        # The page behind the question must not react.
        self.targets = []
        self.buttons += [(cancel, low.cancel), (restart, low.confirm)]

    def draw(self, w, h):
        surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
        self.c = c = cairo.Context(surface)
        self.color(BG)
        c.paint()
        self.scale = min(w/W, h/H)
        self.offset = ((w-W*self.scale)/2, (h-H*self.scale)/2)
        c.translate(*self.offset)
        c.scale(self.scale,self.scale)
        last, f, state = self.sample(), self.text, self.s.state
        for i in range(6):
            a = i * math.pi / 3
            self.hexagon(39 + 10*math.cos(a),28 + 10*math.sin(a),5,"34343c")
        self.hexagon(39,28,5,RED)
        f(66,36,"Pyroclast",22,bold=True,mono=False)
        self.rect(207,18,1,20,LINE)
        model = "NemoChonk Nano 95B · MXFP4" if "nemochonk" in self.s.model.lower() else self.s.model
        f(231,34,model or "Loading model",15,mono=False)
        status = {"idle":"Ready","loading":"Loading","reading":"Prefill","writing":"Decoding","stopped":"Offline"}[state]
        f(508,34,"●  "+status,14,RED,mono=False)
        f(1304,34,f"localhost:{self.m.PORT}",14,SUB,True)
        self.low_ram_switch()
        self.rect(0,56,W,1,LINE)
        f(36,97,"DECODE",13,SUB,bold=True)
        f(109,97,"live" if state=="writing" else "last request",13,DIM)
        f(484,97,"PREFILL",13,SUB,bold=True)
        f(562,97,"live estimate" if self.s.prefill else "estimate" if self.reading else "last read",13,DIM)
        d = f"{self.decode:,.1f}" if self.decode is not None else "—"
        f(31,196,d,min(105,330/max(1,len(d)*.61)))
        f(380,195,"tok/s",14,SUB)
        f(36,229,f"1 slot  ·  {status.lower()}  ·  {self.s.ctx:,} context",13,DIM)
        f(480,155,f"{self.prefill:,.0f}" if self.prefill is not None else "—",49)
        f(718,155,"tok/s",14,SUB)
        pp = self.s.prefill
        if pp:
            f(484,187,f"{pp['equivalent_tokens']/max(1,pp['total']):.0%} of {pp['total']:,} new tokens · {pp['seconds']:.1f} s",13,RED)
        elif self.reading:
            f(484,187,f"{self.reading['total']:,} new tokens · finalizing timing",13,DIM)
        elif last:
            cached = last["cache_n"]/max(1,last["prompt_n"]+last["cache_n"])
            f(484,187,f"{last['prompt_n']:,} in {last['prompt_ms']/1000:.2f} s · {cached:.1%} cached",13,DIM)
        self.chart(36,385,self.series[0])
        self.chart(484,307,self.series[1])
        self.heatmap()
        self.rect(36,502,1268,1,LINE)
        self.targets = []
        for i,(x,label) in enumerate([(36,f"Requests  {self.served}"),(191,"Slots"),(278,f"Hardware  {len(self.cards)} GPUs"),(480,"Logs")]):
            f(x,488,label,14,INK if self.tab==i else SUB,mono=False,bold=self.tab==i)
            width = c.text_extents(label).x_advance
            self.targets.append((x-5,x+width+5))
            if self.tab==i:
                self.rect(x,501,width,2,RED)
        if self.tab==0:
            self.requests(last)
        elif self.tab==1:
            self.rows(36,550,420,[("Slot 0",status),("Maximum context",f"{self.s.ctx:,} tokens"),("Waiting",max(0,self.s.active-1)),("Tokens generated",self.s.total)])
        elif self.tab==2:
            for i,(pci,used,size,sensors) in enumerate(self.cards[:3]):
                x = 36 + i*330
                f(x,544,f"GPU {i}   {pci}",15,RED)
                busy = sensors.get("memory_busy")
                self.rows(x,580,270,[
                    ("VRAM used",f"{used:.1f} / {size:.1f} GiB"),
                    ("GPU load",f"{sensors.get('load','—')} %"),
                    ("Memory controller",f"{busy}%" if busy is not None else "N/A")])
                self.rect(x,640,270,5,LINE)
                if busy is not None:
                    self.rect(x,640,270*busy/100,5,RED)
                self.rows(x,675,270,[
                    ("Junction",f"{sensors.get('hot','—')} °C"),
                    ("Power",f"{sensors.get('power','—')} W"),
                    ("Core / VRAM",f"{sensors.get('clock','—')} / {sensors.get('mclk','—')} MHz"),
                    ("PCIe link",sensors.get("link","—")),
                    ("Active GPU / memory",sensors.get("means","—"))])
            f(36,792,"Active averages: last 30 samples during requests. Memory % measures controller activity, not GB/s.",13,DIM)
            if self.s.ram:
                self.rows(1030,580,260,[("CPU",f"{self.s.cpu:.1f} %"),("RAM",f"{self.s.ram.percent:.1f} %")])
        else:
            for i,line in enumerate(self.logs[-11:]):
                f(36,538+i*24,line[:158],13,SUB)
        self.rect(0,803,W,1,LINE)
        f(36,827,"Pyroclast",13,RED)
        low = self.m.LOW
        if low.working:
            f(140,827,f"Restarting with low RAM mode {low.name(low.target)} · {time.time()-low.began:.0f} s",13,RED)
        elif time.time() < low.until:
            f(140,827,low.said[1][:146],13,RED)
        else:
            f(140,827,(self.logs[-1] if self.logs else status)[:146],13,DIM)
        if low.asked is not None:
            self.low_ram_dialog()
        surface.flush()
        return GLib.Bytes.new(bytes(surface.get_data()))


def run(m):
    view = Dashboard(m)
    win = Gtk.Window(title="Pyroclast · Console")
    win.set_default_size(W,H)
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
    css.load_from_data(b"tooltip, tooltip.background { background-color: #15151a; border: 1px solid #5a5a64; }")
    Gtk.StyleContext.add_provider_for_screen(Gdk.Screen.get_default(), css, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)
    layout.set_has_tooltip(True)
    layout.connect("query-tooltip", tooltip)
    def pointer(_,event):
        x,y = view.pointer = tuple((v-o)/view.scale for v,o in zip((event.x,event.y),view.offset))
        if event.type != Gdk.EventType.BUTTON_PRESS:
            return
        for box,action in view.buttons:
            if view.over(box):
                action()
                return
        if 460<y<505:
            for i,(left,right) in enumerate(view.targets):
                if left<=x<=right:
                    view.tab = i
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
    if not available():
        raise SystemExit("Pyroclast dashboard needs GTK and a graphical display.")
    lock = monitor.only_one()
    if lock:
        run(monitor)
