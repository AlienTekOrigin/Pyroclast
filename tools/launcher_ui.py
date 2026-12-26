#!/usr/bin/env python3
"""Terminal skins for the NemoChonk launcher.

The original nemo-tp.sh remains the source of truth for engine settings.  This
wrapper only changes what a person sees in a terminal; redirected output and
log files stay plain.

Examples:
    python3 tools/launcher_ui.py --style ember --preview
    python3 tools/launcher_ui.py --style panel -- ./nemo-tp.sh
"""
import argparse
import os
import re
import shutil
import signal
import subprocess
import sys
import time

# The same ember palette as tools/monitor.py.
PAPER, ASH, RUST, EMBER, FLAME = (23, 17, 14), (46, 35, 29), (138, 59, 22), (217, 88, 28), (255, 160, 77)
NAME, TITLE, TEXT, DIM, LINE = (255, 244, 236), (255, 184, 122), (226, 205, 191), (160, 140, 128), (74, 56, 46)
GOOD, WARN, BAD = FLAME, (255, 214, 90), (255, 86, 70)
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def c(rgb, text, bold=False):
    return f"\x1b[{'1;' if bold else ''}38;2;{rgb[0]};{rgb[1]};{rgb[2]}m{text}\x1b[0m"


def mix(a, b, t):
    return tuple(int(x + (y - x) * max(0, min(1, t))) for x, y in zip(a, b))


def visible(text):
    return len(ANSI.sub("", text))


def fit(text, width):
    """Pad or trim a line without counting ANSI colour sequences."""
    size = visible(text)
    if size <= width:
        return text + " " * (width - size)
    return ANSI.sub("", text)[:width]


def panel(title, lines, width=76, rgb=LINE):
    """A rounded panel in the monitor's visual language."""
    top = c(rgb, "╭─ ") + c(TITLE, title, True) + " "
    top += c(rgb, "─" * max(0, width - visible(top) - 1) + "╮")
    body = [c(rgb, "│ ") + fit(line, width - 4) + c(rgb, " │") for line in lines]
    return [top, *body, c(rgb, "╰" + "─" * (width - 2) + "╯")]


# A compact version of the monitor's block lettering.  It is used only when
# the terminal is wide enough; narrow terminals get the panel title instead.
LETTERS = dict(
    P="██████╗ |██╔══██╗|██████╔╝|██╔═══╝ |██║     |╚═╝     ",
    Y="██╗   ██╗|╚██╗ ██╔╝| ╚████╔╝ |  ╚██╔╝  |   ██║   |   ╚═╝   ",
    R="██████╗ |██╔══██╗|██████╔╝|██╔══██╗|██║  ██║|╚═╝  ╚═╝",
    O=" ██████╗ |██╔═══██╗|██║   ██║|██║   ██║|╚██████╔╝| ╚═════╝ ",
    C=" ██████╗|██╔════╝|██║     |██║     |╚██████╗| ╚═════╝",
    L="██╗     |██║     |██║     |██║     |███████╗|╚══════╝",
    A=" █████╗ |██╔══██╗|███████║|██╔══██║|██║  ██║|╚═╝  ╚═╝",
    S="███████╗|██╔════╝|███████╗|╚════██║|███████║|╚══════╝",
    T="████████╗|╚══██╔══╝|   ██║   |   ██║   |   ██║   |   ╚═╝   ",
)
WORD = [" " + "".join(LETTERS[x].split("|")[r] for x in "PYROCLAST") for r in range(6)]


def banner():
    out = []
    for row, text in enumerate(WORD):
        colour = mix(NAME, FLAME, row / 5)
        out.append("".join(c(colour, ch) if ch != " " else " " for ch in text))
    return out


def launch_details():
    port = os.environ.get("PYROCLAST_PORT", "7878")
    log = os.environ.get("PYROCLAST_LOG", "nemo-tp.log")
    distributed = os.environ.get("PYROCLAST_TP", "1") != "0" and os.environ.get("PYROCLAST_FALLBACK", "0") != "1"
    return [
        c(DIM, "Mode  ") + c(TEXT, "distributed TP" if distributed else "single-GPU fallback"),
        c(DIM, "Endpoint  ") + c(TEXT, f"0.0.0.0:{port}"),
        c(DIM, "Log  ") + c(TEXT, log),
        c(DIM, "Engine settings and log contents are unchanged."),
    ]


def header(style):
    if style == "minimal":
        return [c(FLAME, "PYROCLAST ENGINE", True), c(DIM, "launcher · minimal"), ""]
    lines = launch_details()
    if style == "ember" and shutil.get_terminal_size((100, 30)).columns >= 100:
        return [*banner(), *panel("Engine launcher", lines, 108)]
    return panel("Pyroclast engine", lines, 76)


def paint(line, style):
    """Colour status lines while leaving the engine's actual text intact."""
    text = line.rstrip("\n")
    if not text:
        return "\n"
    upper = text.upper()
    if any(word in upper for word in ("ERROR", "FAILED", "FATAL")):
        colour = BAD
    elif "WARNING" in upper or "WARN" in upper:
        colour = WARN
    elif any(word in upper for word in ("READY", "STATUS=OK", "SUCCESS")):
        colour = GOOD
    elif any(word in upper for word in ("LAUNCH", "MODE=", "COMMAND:")):
        colour = TITLE
    else:
        colour = TEXT if style != "minimal" else DIM
    rendered = c(colour, text)
    if style == "panel":
        rendered = c(LINE, "│ ") + rendered + c(LINE, " │")
    return rendered + "\n"


def wait_for(child):
    try:
        code = child.wait()
    except KeyboardInterrupt:
        child.send_signal(signal.SIGINT)
        code = child.wait()
    return code if code >= 0 else 128 - code


def run(command, style, force_color):
    styled = force_color or (sys.stdout.isatty() and not os.environ.get("NO_COLOR"))
    if not styled:
        try:
            child = subprocess.Popen(command)
        except OSError as exc:
            print(f"launcher: {exc}", file=sys.stderr)
            return 127
        return wait_for(child)

    for line in header(style):
        print(line)
    sys.stdout.flush()
    try:
        child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    except OSError as exc:
        print(c(BAD, f"launcher: {exc}"))
        return 127
    try:
        for line in child.stdout:
            sys.stdout.write(paint(line, style))
            sys.stdout.flush()
    finally:
        child.stdout.close()
    return wait_for(child)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--style", choices=("ember", "panel", "minimal"), required=True)
    parser.add_argument("--preview", action="store_true", help="draw the launcher header without starting the engine")
    parser.add_argument("--force-color", action="store_true", help="use colour even when stdout is redirected")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="command to run, after --")
    args = parser.parse_args()
    command = args.command[1:] if args.command and args.command[0] == "--" else args.command
    if args.preview:
        for line in header(args.style):
            print(line)
        return 0
    if not command:
        parser.error("provide a command after --")
    force_color = args.force_color or os.environ.get("PYROCLAST_LAUNCHER_FORCE_COLOR") == "1"
    return run(command, args.style, force_color)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
