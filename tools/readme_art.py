"""Draws the pictures of README.md from the saved BetterBench run: python tools/readme_art.py"""
import json, random, statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "docs/bench-results/2026-12-20-betterbench-same-pc"  # Avalon-TP, on the same PC
FASTER = ROOT / "docs/bench-results/2026-12-20-betterbench-faster"  # Pyroclast: two runs, taken together
OUT = ROOT / "docs/img"
FONT = "font-family=\"'Segoe UI',system-ui,-apple-system,'Helvetica Neue',Arial,sans-serif\""
TASKS = {"json": "JSON", "file_edit": "File edit", "math": "Math", "code": "Code", "summarization": "Summary", "prose": "Prose", "reasoning": "Reasoning", "chat": "Chat"}
MODES = {"light": dict(bg="#ffffff", ink="#191919", soft="#666666", line="#e3e3e3", c=("#f47230", "#257de0", "#00b894")),
         "dark": dict(bg="#191919", ink="#efefef", soft="#9c9c9c", line="#383838", c=("#e76624", "#338ced", "#00a888"))}


def bars(name, title, note, series, rows, top, step, unit):
    """Grouped horizontal bars; the first series carries its values."""
    W, X0, X1, B, GAP, HEAD = 880, 118, 800, 13, 2, 112
    band = len(series) * (B + GAP) + 16
    H = HEAD + band * len(rows) + 34
    for mode, m in MODES.items():
        t = lambda x, y, s, size=14, fill=m["ink"], more="": f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" {more}>{s}</text>'
        o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" {FONT} role="img" aria-label="{title}. {note}">', f'<rect width="{W}" height="{H}" rx="10" fill="{m["bg"]}"/>',
             t(24, 34, title, 20, more='font-weight="600"'), t(24, 57, note, 14, m["soft"])]
        x = 24
        for i, s in enumerate(series):
            o += [f'<rect x="{x}" y="75" width="12" height="12" rx="3" fill="{m["c"][i]}"/>', t(x + 18, 86, s)]
            x += 46 + len(s) * 7.3
        px = lambda v: X0 + (X1 - X0) * v / top
        for v in range(0, top + 1, step):
            o += [f'<line x1="{px(v):.1f}" x2="{px(v):.1f}" y1="{HEAD - 8}" y2="{H - 30}" stroke="{m["line"]}"/>', t(px(v), H - 12, f"{v:,}" + (unit if v == top else ""), 13, m["soft"], 'text-anchor="middle"')]
        for r, (label, *vals) in enumerate(rows):
            y = HEAD + r * band
            o.append(t(X0 - 12, y + len(vals) * (B + GAP) / 2 + 4, label, 14, more='text-anchor="end"'))
            for i, v in enumerate(vals):
                y1, w = y + i * (B + GAP), px(v) - X0
                o.append(f'<path d="M{X0} {y1}h{w - 4:.1f}a4 4 0 0 1 4 4v{B - 8}a4 4 0 0 1 -4 4h-{w - 4:.1f}z" fill="{m["c"][i]}"/>')
                if i == 0: o.append(t(X0 + w + 7, y1 + 11, (f"{v:,.1f}" if top < 1000 else f"{v:,}"), 13, more='font-weight="600"'))
        (OUT / f"{name}-{mode}.svg").write_text("\n".join(o + ["</svg>\n"]), encoding="utf8", newline="\n")


def hero(stats):
    """Name, numbers and the idea: a field of experts, some of them glowing on the graphics card (an illustration, not data)."""
    W, H, rnd = 880, 330, random.Random(7)
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" {FONT} role="img" aria-label="Pyroclast: a 95-billion-parameter AI model on one Radeon graphics card. Measured on an RX 7900 XTX: ' + ", ".join(f"{a} {b}" for a, b in stats) + '">',
         f'<rect width="{W}" height="{H}" rx="14" fill="#17110e"/>']
    paths = {c: [] for c in ("#2e231d", "#8a3b16", "#d9581c", "#ffa04d")}
    for c in range(64):
        for r in range(14):  # one dot for 16 experts; hotter towards the lower right
            heat = (c / 63) * 0.75 + (r / 13) * 0.25 + rnd.gauss(0, 0.16)
            k = "#ffa04d" if heat > 0.93 else "#d9581c" if heat > 0.76 else "#8a3b16" if heat > 0.62 else "#2e231d"
            paths[k].append(f"M{370 + c * 7.6:.1f} {28 + r * 11.5:.1f}h4v4h-4z")
    o += [f'<path fill="{k}" d="{"".join(v)}"/>' for k, v in paths.items()]
    o += ['<text x="36" y="92" font-size="62" font-weight="700" fill="#fff4ec" letter-spacing="-1.5">Pyroclast</text>',
          '<text x="39" y="130" font-size="20" fill="#e2cdbf">A 95-billion-parameter AI model</text>', '<text x="39" y="157" font-size="20" fill="#e2cdbf">on one Radeon graphics card</text>',
          f'<line x1="36" x2="{W - 36}" y1="216" y2="216" stroke="#4a382e"/>']
    for i, (a, b) in enumerate(stats):
        o += [f'<text x="{36 + i * 207}" y="262" font-size="32" font-weight="600" fill="#ffffff">{a}</text>', f'<text x="{37 + i * 207}" y="290" font-size="15" fill="#c9b3a5">{b}</text>']
    o.append('<text x="37" y="315" font-size="12" fill="#a08c80">Measured on a Radeon RX 7900 XTX with a Ryzen 9 9950X3D</text>')
    (OUT / "hero.svg").write_text("\n".join(o + ["</svg>\n"]), encoding="utf8", newline="\n")


def flow():
    """How one answer comes about."""
    W, H = 880, 300
    for mode, m in MODES.items():
        fill, (hot, cool, _) = {"light": "#f5f5f5", "dark": "#262626"}[mode], m["c"]
        o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" {FONT} role="img" aria-label="Your text and pictures are read in blocks. For every layer the graphics card and the processor work at the same time. The result is the next tokens, which go into the answer; a draft head guesses what follows, and the guesses are checked in the next pass.">',
             f'<defs><marker id="a" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" orient="auto"><path d="M0 0L8 4L0 8z" fill="{m["soft"]}"/></marker></defs>', f'<rect width="{W}" height="{H}" rx="10" fill="{m["bg"]}"/>']
        def text(x, y, s, size=14, colour=m["ink"], weight=400): o.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{colour}" text-anchor="middle">{s}</text>')
        def box(x, y, w, h, head, *rest, edge=m["line"]):
            o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" stroke="{edge}" stroke-width="1.5"/>')
            top = y + h / 2 + 5 - 9 * len(rest)
            text(x + w / 2, top, head, 15, weight=600)
            for i, r in enumerate(rest): text(x + w / 2, top + 19 * (i + 1), r, 13, m["soft"])
        def arrow(path): o.append(f'<path d="{path}" fill="none" stroke="{m["soft"]}" stroke-width="1.5" marker-end="url(#a)"/>')
        box(20, 76, 120, 74, "Your chat", "text, pictures")
        box(172, 76, 134, 74, "Read", "in blocks of up to", "16,384 tokens")
        o.append(f'<rect x="338" y="18" width="244" height="190" rx="10" fill="none" stroke="{m["line"]}" stroke-width="1.5"/>')
        text(460, 42, "For every layer, at the same time", 13, m["soft"])
        box(354, 54, 212, 64, "Graphics card", "attention, popular experts", edge=hot)
        box(354, 130, 212, 64, "Processor", "the other experts, from RAM", edge=cool)
        box(614, 76, 110, 74, "Next", "tokens")
        box(756, 76, 104, 74, "Answer")
        box(580, 232, 178, 52, "Draft head", "guesses what follows")
        for p in ("M140 113H170", "M306 113H336", "M582 113H612", "M724 113H754", "M669 150V230", "M580 258H460V210"): arrow(p)
        text(508, 251, "checked in", 13, m["soft"]); text(508, 276, "the next pass", 13, m["soft"])
        (OUT / f"flow-{mode}.svg").write_text("\n".join(o + ["</svg>\n"]), encoding="utf8", newline="\n")


OUT.mkdir(exist_ok=True)
flow()
median = statistics.median


def load(name, kind):
    """The saved runs of one engine."""
    files = [FASTER / f"new-{i}-{kind}.json" for i in (1, 2)] if name == "pyroclast" else [RUNS / f"{name}-{kind}.json"]
    return [json.load(open(f, encoding="utf8")) for f in files]


def writing(name):
    """Median speed per task, the weighted average and the weighted time to the first token."""
    ds = load(name, "writing")
    med = lambda key: {k: median(r[key] for d in ds for r in d["single_stream"][k] if r["ok"]) for k in TASKS}
    mean = lambda m: sum(m[k] * w for k, w in ds[0]["config"]["weights"].items()) / sum(ds[0]["config"]["weights"].values())
    speed = med("decode_tps")
    return speed, mean(speed), mean(med("ttft_ms"))


def reading(name):
    ds = load(name, "reading")
    return {p["target_depth"]: median(x for d in ds for q in d["prefill"] if q["target_depth"] == p["target_depth"] for x in q["pp_tps"]) for p in ds[0]["prefill"]}


W = [writing(n) for n in ("pyroclast", "avalon-tp-dflash2", "avalon-tp-mtp")]
R = [reading(n) for n in ("pyroclast", "avalon-tp-dflash2-ub16384", "avalon-tp-dflash2")]
rows = sorted(((n, *(w[0][k] for w in W)) for k, n in TASKS.items()), key=lambda r: -r[1])
depths = [(f"{d // 1000}K tokens", *(round(r[d]) for r in R)) for d in sorted(R[0])]
for r in rows: print(f"| {r[0]} | " + " | ".join(f"{v:.1f}" for v in r[1:]) + f" | {r[1] / max(r[2:]):.2f}x |")
print("| **Weighted average** | " + " | ".join(f"**{w[1]:.1f}**" for w in W) + f" | **{W[0][1] / max(w[1] for w in W[1:]):.2f}x** |\nfirst token (ms): " + ", ".join(f"{w[2]:.0f}" for w in W))
for r in depths: print(f"| {r[0]} | " + " | ".join(f"{v:,}" for v in r[1:]) + f" | {r[1] / max(r[2:]):.2f}x |")
bars("writing", "Writing speed by kind of task", "Tokens per second, higher is better. Same PC, same model file, same test.", ["Pyroclast", "Avalon-TP with DFlash2 drafts", "Avalon-TP with MTP drafts"], rows, 250, 50, "")
bars("reading", "Reading speed by prompt length", "Prompt tokens per second, higher is better. Same PC, same model file, same test.", ["Pyroclast", "Avalon-TP, blocks of 16,384", "Avalon-TP, blocks of 4,096"], depths, 4000, 1000, "")
best = max(R[0], key=R[0].get)
hero([(f"{W[0][1]:.1f} tok/s", "writing speed"), (f"{R[0][best]:,.0f} tok/s", f"reading speed, {best // 1000}K prompt"), (f"{W[0][2] / 1000:.2f} s", "to the first token"), ("524,288", "tokens of context")])
