"""Draws the pictures of README.md from the saved BetterBench run: python tools/readme_art.py"""
import json, random, statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUN = json.load(open(ROOT / "docs/bench-results/2026-12-20-betterbench-quick/results.json", encoding="utf8"))
OUT = ROOT / "docs/img"
FONT = "font-family=\"'Segoe UI',system-ui,-apple-system,'Helvetica Neue',Arial,sans-serif\""
# The other two columns are from the Avalon-TP card (docs/BENCHMARKS.md), on other hardware.
WRITE = {"json": ("JSON", 111.7, 156.5), "file_edit": ("File edit", 103.3, 159.5), "math": ("Math", 109.0, 167.7), "code": ("Code", 88.3, 166.5),
         "summarization": ("Summary", 109.6, 163.0), "prose": ("Prose", 84.8, 141.4), "reasoning": ("Reasoning", 91.3, 125.7), "chat": ("Chat", 82.0, 129.4)}
READ = [("2K tokens", 2654, 829), ("8K tokens", 3588, 1172), ("16K tokens", 3779, 1336), ("32K tokens", 3712, 1327)]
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
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" {FONT} role="img" aria-label="Pyroclast: a 95-billion-parameter AI model on one gaming graphics card. ' + ", ".join(f"{a} {b}" for a, b in stats) + '">',
         f'<rect width="{W}" height="{H}" rx="14" fill="#17110e"/>']
    paths = {c: [] for c in ("#2e231d", "#8a3b16", "#d9581c", "#ffa04d")}
    for c in range(64):
        for r in range(14):  # one dot for 16 experts; hotter towards the lower right
            heat = (c / 63) * 0.75 + (r / 13) * 0.25 + rnd.gauss(0, 0.16)
            k = "#ffa04d" if heat > 0.93 else "#d9581c" if heat > 0.76 else "#8a3b16" if heat > 0.62 else "#2e231d"
            paths[k].append(f"M{370 + c * 7.6:.1f} {28 + r * 11.5:.1f}h4v4h-4z")
    o += [f'<path fill="{k}" d="{"".join(v)}"/>' for k, v in paths.items()]
    o += ['<text x="36" y="92" font-size="62" font-weight="700" fill="#fff4ec" letter-spacing="-1.5">Pyroclast</text>',
          '<text x="39" y="130" font-size="20" fill="#e2cdbf">A 95-billion-parameter AI model</text>', '<text x="39" y="157" font-size="20" fill="#e2cdbf">on one gaming graphics card</text>',
          f'<line x1="36" x2="{W - 36}" y1="216" y2="216" stroke="#4a382e"/>']
    for i, (a, b) in enumerate(stats):
        o += [f'<text x="{36 + i * 207}" y="262" font-size="32" font-weight="600" fill="#ffffff">{a}</text>', f'<text x="{37 + i * 207}" y="290" font-size="15" fill="#c9b3a5">{b}</text>']
    (OUT / "hero.svg").write_text("\n".join(o + ["</svg>\n"]), encoding="utf8", newline="\n")


OUT.mkdir(exist_ok=True)
mine = {k: statistics.median(r["decode_tps"] for r in v if r["ok"]) for k, v in RUN["single_stream"].items()}
print({k: round(v, 1) for k, v in mine.items()})
rows = sorted(((n, mine[k], a, b) for k, (n, a, b) in WRITE.items()), key=lambda r: -r[1])
bars("writing", "Writing speed by kind of task", "Tokens per second, higher is better. Different PCs: see the note below the chart.", ["Pyroclast, one RX 7900 XTX", "Avalon-TP, one RX 7900 XT", "Avalon-TP, two RX 7900 XT"], rows, 200, 50, "")
bars("reading", "Reading speed by prompt length", "Prompt tokens per second, higher is better. Different PCs: see the note below the chart.", ["Pyroclast, one RX 7900 XTX", "Avalon-TP, one RX 7900 XT"], READ, 4000, 1000, "")
hero([("169.5 tok/s", "writing speed"), ("3,779 tok/s", "reading speed, 16K prompt"), ("0.23 s", "to the first token"), ("524,288", "tokens of context")])