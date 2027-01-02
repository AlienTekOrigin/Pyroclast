"""Builds docs/benchmarks/community.md and its chart from docs/benchmarks/community.json: speeds that other people measured.

A new report is one more entry in the JSON file. `writes` holds one number or the lowest and highest, `reads` the fastest and the length of
that prompt (null if not told), `at` the issue or pull request. Then: python tools/community.py"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "docs/benchmarks/community.md"
ROWS = json.loads((ROOT / "docs/benchmarks/community.json").read_text(encoding="utf8"))
CARDS = {"RX 7900 XTX": "24 GB, RDNA 3", "RX 7900 XT": "20 GB, RDNA 3", "RX 9070 XT": "16 GB, RDNA 4", "RX 7800 XT": "16 GB, RDNA 3",
         "RX 9060 XT": "16 GB, RDNA 4", "RX 6950 XT": "16 GB, RDNA 2", "RX 6800 XT": "16 GB, RDNA 2", "RX 6800M": "12 GB, RDNA 2, in laptops",
         "RX 6600M": "8 GB, RDNA 2, in laptops", "2x RX 6800 XT": "2 x 16 GB, RDNA 2, with #87, which is not part of Pyroclast"}
MODELS = ["Qwen4 35B-A3B", "NemoChonk Nano 95B", "Muse Glimmer 1.5 30B", "Qwen3.8-Flash-Next", "DeepSeek V4.1 Flash", "Hy4.1 Flash", "Gemma 4 26B-A4B"]
FONT = "font-family=\"'Segoe UI',system-ui,-apple-system,'Helvetica Neue',Arial,sans-serif\""
LOOK = {"light": dict(page="#f3f3f3", card="#ffffff", ink="#191919", soft="#666666", line="#dedede", fire=("#dd3f12", "#f9a03c")),
        "dark": dict(page="#0a0a0a", card="#191919", ink="#f2f2f2", soft="#9c9c9c", line="#2e2e2e", fire=("#d8420f", "#f99a3a"))}

for r in ROWS:
    assert r["card"] in CARDS and r["model"] in MODELS and (r["writes"] or r["reads"]), r

low = lambda r: r["writes"][0] if r["writes"] else 0
read = lambda r: r["reads"][0] if r["reads"] else 0
link = lambda r: f"[#{r['at']}](https://github.com/AlienTekOrigin/Pyroclast/issues/{r['at']})"
fast = lambda rows: sorted(rows, key=lambda r: (-low(r), -read(r)))


def writes(r):
    return " to ".join(str(int(x + .5)) for x in r["writes"]) if r["writes"] else ""


def reads(r):
    if not r["reads"]: return ""
    n = r["reads"][1]
    return f"{r['reads'][0]:,}" + (f" ({n / 1000:.0f}K)" if n else "")


def best(card, model, key):
    rows = [r for r in ROWS if r["card"] == card and r["model"] == model and key(r)]
    return max(rows, key=key) if rows else None


def summary():
    """The fastest report of every card for every model, fastest first."""
    o = []
    for m in MODELS:
        o += [f"**{m}**", "", "| Graphics card | Writes, tokens/s | File | Reads up to, tokens/s | File |", "| --- | ---: | --- | ---: | --- |"]
        for c in sorted(CARDS, key=lambda c: -low(best(c, m, low) or {"writes": None})):
            w, r = best(c, m, low), best(c, m, read)
            if w or r:
                name = lambda x: f"{x['file']}, {link(x)}" if x else ""
                o.append(f"| {c} | {'**' + writes(w) + '**' if w else ''} | {name(w)} | {reads(r) if r else ''} | {name(r)} |")
        o.append("")
    return o


def table(rows):
    o = ["| Writes | Reads up to | File | PC | Pyroclast | How it was measured | Report |", "| ---: | ---: | --- | --- | --- | --- | --- |"]
    return o + [f"| {'**' + writes(r) + '**' if r['writes'] else ''} | {reads(r)} | {r['file']} | {r['pc']} | {r['version']} | {r['test']} | {link(r)}, {r['by']} |" for r in fast(rows)] + [""]


def cards():
    o = []
    for c, about in CARDS.items():
        o += [f"### {c}", "", about, ""]
        for m in sorted(MODELS, key=lambda m: -low(best(c, m, low) or {"writes": None})):
            rows = [r for r in ROWS if r["card"] == c and r["model"] == m]
            if rows: o += [f"**{m}**", ""] + table(rows)
    return o


def chart():
    """One row per card and model: the fastest report for writing and for reading."""
    groups = [(m, sorted((c for c in CARDS if best(c, m, low) or best(c, m, read)), key=lambda c: -low(best(c, m, low) or {"writes": None}))) for m in MODELS]
    H = 82 + sum(44 + 26 * len(cs) for _, cs in groups) + 34
    label = "Fastest speeds reported by users, in tokens per second. " + " ".join(
        f"{m}: " + "; ".join(f"{c} writes {writes(best(c, m, low))}" + (f", reads {read(best(c, m, read)):,}" if best(c, m, read) else "") for c in cs) + "." for m, cs in groups)
    for mode, k in LOOK.items():
        o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 {H}" width="880" height="{H}" role="img" aria-label="{label}" {FONT}>',
             f'<defs><linearGradient id="fire"><stop stop-color="{k["fire"][0]}"/><stop offset="1" stop-color="{k["fire"][1]}"/></linearGradient></defs>',
             f'<rect x=".5" y=".5" width="879" height="{H - 1}" rx="14" fill="{k["card"]}" stroke="{k["line"]}"/>']
        text = lambda x, y, s, size=13, soft=False, weight=400: o.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{k["soft" if soft else "ink"]}">{s}</text>')
        panels = ((178, 250, "Writing", low, writes), (548, 250, "Reading", read, lambda r: f"{read(r):,}"))
        for x, _, title, _, _ in panels:
            text(x, 34, title, 15, weight=600)
            text(x, 53, "tokens per second, fastest report", 12.5, True)
        y = 82
        for i, (m, cs) in enumerate(groups):
            if i: o.append(f'<path d="M24 {y - 12}H856" stroke="{k["line"]}"/>')
            text(24, y + 14, m, 15, weight=600)
            for j, c in enumerate(cs):
                at = y + 26 + j * 26
                text(24, at + 14, c, 13, True)
                for x, w, _, key, told in panels:
                    r = best(c, m, key)
                    if not r: continue
                    # one scale per model: files and tests differ too much between the models
                    n = max(3, w * key(r) / max(key(best(d, m, key)) for d in cs if best(d, m, key)))
                    o.append(f'<path d="M{x} {at + 2}h{n - 3:.1f}a3 3 0 0 1 3 3v10a3 3 0 0 1 -3 3h{3 - n:.1f}z" fill="url(#fire)"/>')
                    text(x + round(n) + 8, at + 14.5, told(r) + (f'<tspan fill="{k["soft"]}" font-weight="400" font-size="11.5">  {r["bits"]}</tspan>' if r["bits"] else ""), 13, weight=600)
            y += 44 + 26 * len(cs)
        text(24, H - 16, "Different PCs, files, versions and tests: a rough guide, not a ranking of the cards. Each model has its own scale.", 12.5, True)
        (ROOT / f"docs/img/community-{mode}.svg").write_text("\n".join(o + ["</svg>\n"]), encoding="utf8", newline="\n")
    return ["<picture>", '  <source media="(prefers-color-scheme: dark)" srcset="../img/community-dark.svg">',
            f'  <img src="../img/community-light.svg" width="880" alt="{label}">', "</picture>"]


def fill(text, key, lines):
    a, z = f"<!-- {key}: filled in by tools/community.py -->", f"<!-- end of {key} -->"
    return text[:text.index(a) + len(a)] + "\n\n" + "\n".join(lines).strip("\n") + "\n\n" + text[text.index(z):]


t = PAGE.read_text(encoding="utf8")
for key, lines in (("chart", chart()), ("summary", summary()), ("cards", cards())): t = fill(t, key, lines)
PAGE.write_text(t, encoding="utf8", newline="\n")
print(f"{len(ROWS)} results from {len({r['by'] for r in ROWS})} people on {len({r['card'] for r in ROWS})} cards")
