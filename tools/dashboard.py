"""Pyroclast's local GTK monitor. The terminal view uses the same server watcher."""
import glob
import json
import math
import os
import sys
import textwrap
import threading
import time
from collections import deque

import cairo
import gi
gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
from gi.repository import Gdk, GdkPixbuf, GLib, Gtk

W, H = 1340, 840
BG, LINE, INK, SUB, DIM = "090b0d", "22272a", "edf0f1", "adb5ba", "879197"
ORANGE, PEACH = "ff8648", "ffb284"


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
                    self.cards = hardware(self.m)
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
        self.color("c5d0d4")
        c.set_line_width(1.6)
        c.stroke_preserve()
        c.line_to(x + width, 438)
        c.line_to(x, 438)
        c.close_path()
        self.color("56636a", .16)
        c.fill()

    def honeycomb(self):
        self.text(864, 97, "EXPERTS", 13, SUB, bold=True)
        for i, label in enumerate(("VRAM", "CPU · RAM")):
            x = 864 + i * 224
            self.hexagon(x + 5, 122, 5.4, INK if not i else DIM)
            self.text(x + 18, 127, label, 13, SUB)
            ratio = (self.split if i else 1 - self.split) if self.split is not None else None
            self.text(x, 155, f"{ratio:.1%}" if ratio is not None else "—", 19, bold=True)
        group = self.snapshot.get("group", 32)
        count = math.ceil(self.s.experts / group) or 448
        hovered = None
        # NemoChonk's 448 cells fill the panel in rows of 32; Flash-Next's 768 need smaller ones.
        columns, z = (32, 1) if count <= 448 else (40, .8)
        for i in range(count):
            row, col = divmod(i, columns)
            x, y = 871 + (col + .5 * (row % 2)) * 13.45 * z, 214 + row * 11.65 * z
            h = self.heat[i] if i < len(self.heat) else 0
            if h > .025:
                color = "%02x%02x%02x" % (int(41 + 214 * h**.6), int(46 + 112*h), int(49 + 42*h))
                if h > .84:
                    self.hexagon(x, y, 8.3 * z, "8b4e2e")
                self.heat[i] *= .86
            else:
                color = "292e31"
            if math.hypot(x-self.pointer[0], y-self.pointer[1]) < 6.6 * z:
                hovered, color = i, INK
            self.hexagon(x, y, 7.05 * z, color)
        message = f"{group} experts per cell  ·  brighter = more routes"
        if hovered is not None:
            first = hovered * group
            message = f"Experts {first:,}–{first+group-1:,}"
            if self.previous:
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
            f(131, y, f"r_{row['id']}", 13, PEACH)
            f(204, y, row["finish"], 13, PEACH)
            f(334, y, f"{a['predicted_n']:,}", 13, right=True)
            f(425, y, f"{a['predicted_per_second']:.1f}", 13, right=True)
            f(510, y, f"{(a['prompt_ms']+a['predicted_ms'])/1000:.1f} s", 13, right=True)
        if not t:
            f(36, 650, "Waiting for the first request", 13, DIM)
        f(556, 533, "TOKENS PER REQUEST", 13, SUB, bold=True)
        for x, label, color in [(556, "Prompt read", "565e63"), (680,"Generated",ORANGE)]:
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
            self.rect(x, 759-h, 11, h, "565e63")
            self.rect(x, 759-h-g, 11, g, ORANGE)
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
        switch, change = (712, 14, 216, 30), (936, 16, 72, 26)
        self.buttons = [(switch, lambda: low.ask(off=True))]
        lit = usable and self.over(switch)
        self.text(872, 34, f"Low RAM mode · {on:,}" if on else "Low RAM mode", 14, INK if lit else SUB if usable else DIM, True, mono=False)
        if on:
            self.buttons.append((change, low.ask))
            hot = usable and self.over(change)
            self.rect(*change, "3a4246" if hot else LINE)
            self.text(945, 34, "Change", 14, INK if usable else DIM, mono=False)
        self.pill(884, 19, 38, 20, (ORANGE if usable else "8b4e2e") if on else "3a4246" if lit else LINE)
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
        self.rect(x-1, y-1, w+2, h+2, "56636a")
        self.rect(x, y, w, h, "14181b")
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
                self.pill(x+36, line+2, 10, 10, "14181b")
            self.text(x+60, line+12, low.label(n), 14, INK if chosen else SUB, bold=chosen, mono=False)
            self.text(x+w-36, line+12, low.effect(n), 13, SUB if chosen else DIM, True, mono=False)
            self.buttons.append((box, lambda n=n: low.pick(n)))
            line += 32
        line += 22 if choices else 7
        for i, part in enumerate(text):
            for row in textwrap.wrap(part, 68):
                self.text(x+28, line, row, 14, PEACH if i == 1 else SUB, mono=False)
                line += 21
            line += 7
        cancel, restart = (x+w-362, y+h-56, 110, 34), (x+w-238, y+h-56, 210, 34)
        for box, label, color, ink in ((cancel, "Cancel", "3a4246" if self.over(cancel) else LINE, INK),
                                       (restart, "Apply and Restart Now", (LINE if low.asked == low.on() else PEACH if self.over(restart) else ORANGE), DIM if low.asked == low.on() else BG)):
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
            self.hexagon(39 + 10*math.cos(a),28 + 10*math.sin(a),5,"33393c")
        self.hexagon(39,28,5,ORANGE)
        f(66,36,"Pyroclast",22,bold=True,mono=False)
        self.rect(207,18,1,20,LINE)
        model = "NemoChonk Nano 95B · MXFP4" if "nemochonk" in self.s.model.lower() else "Qwen3.8-Flash-Next · Q4_K_M" if "flash-next" in self.s.model.lower() else self.s.model
        f(231,34,model or "Loading model",15,mono=False)
        status = {"idle":"Ready","loading":"Loading","reading":"Prefill","writing":"Decoding","stopped":"Offline"}[state]
        f(508,34,"●  "+status,14,PEACH,mono=False)
        f(1304,34,f"Console    /    localhost:{self.m.PORT}",14,SUB,True)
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
            f(484,187,f"{pp['equivalent_tokens']/max(1,pp['total']):.0%} of {pp['total']:,} new tokens · {pp['seconds']:.1f} s",13,PEACH)
        elif self.reading:
            f(484,187,f"{self.reading['total']:,} new tokens · finalizing timing",13,DIM)
        elif last:
            cached = last["cache_n"]/max(1,last["prompt_n"]+last["cache_n"])
            f(484,187,f"{last['prompt_n']:,} in {last['prompt_ms']/1000:.2f} s · {cached:.1%} cached",13,DIM)
        self.chart(36,385,self.series[0])
        self.chart(484,307,self.series[1])
        self.honeycomb()
        self.rect(36,502,1268,1,LINE)
        self.targets = []
        for i,(x,label) in enumerate([(36,f"Requests  {self.served}"),(191,"Slots"),(278,f"Hardware  {len(self.cards)} GPUs"),(480,"Logs")]):
            f(x,488,label,14,INK if self.tab==i else SUB,mono=False,bold=self.tab==i)
            width = c.text_extents(label).x_advance
            self.targets.append((x-5,x+width+5))
            if self.tab==i:
                self.rect(x,501,width,2,ORANGE)
        if self.tab==0:
            self.requests(last)
        elif self.tab==1:
            self.rows(36,550,420,[("Slot 0",status),("Maximum context",f"{self.s.ctx:,} tokens"),("Waiting",max(0,self.s.active-1)),("Tokens generated",self.s.total)])
        elif self.tab==2:
            for i,(pci,used,size,sensors) in enumerate(self.cards[:3]):
                x = 36 + i*330
                f(x,544,f"GPU {i}   {pci}",15,PEACH)
                busy = sensors.get("memory_busy")
                self.rows(x,580,270,[
                    ("VRAM used",f"{used:.1f} / {size:.1f} GiB"),
                    ("GPU load",f"{sensors.get('load','—')} %"),
                    ("Memory controller",f"{busy}%" if busy is not None else "N/A")])
                self.rect(x,640,270,5,LINE)
                if busy is not None:
                    self.rect(x,640,270*busy/100,5,ORANGE)
                self.rows(x,675,270,[
                    ("Junction",f"{sensors.get('hot','—')} °C"),
                    ("Power",f"{sensors.get('power','—')} W"),
                    ("Clock",f"{sensors.get('clock','—')} MHz")])
            f(36,777,"Memory controller activity is the percentage of time busy, not a measurement of GB/s.",13,DIM)
            if self.s.ram:
                self.rows(1030,580,260,[("CPU",f"{self.s.cpu:.1f} %"),("RAM",f"{self.s.ram.percent:.1f} %")])
        else:
            for i,line in enumerate(self.logs[-11:]):
                f(36,538+i*24,line[:158],13,SUB)
        self.rect(0,803,W,1,LINE)
        f(36,827,"Pyroclast",13,PEACH)
        low = self.m.LOW
        if low.working:
            f(140,827,f"Restarting with low RAM mode {low.name(low.target)} · {time.time()-low.began:.0f} s",13,PEACH)
        elif time.time() < low.until:
            f(140,827,low.said[1][:146],13,PEACH)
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
    def refresh():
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
