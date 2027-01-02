"""The part of CHANGELOG.md about one version, as the text of its release on GitHub:

    python tools/release_notes.py 0.7.7

Links into the repository are made whole, because that page lies elsewhere. Without an entry for the version it fails."""
import re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITE = "https://github.com/AlienTekOrigin/Pyroclast"


def notes(text, version):
    found = re.search(rf"^## {re.escape(version)}(?: [^\n]*)?\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    if not found or not found[1].strip(): sys.exit(f"CHANGELOG.md has no entry for {version}")
    body = re.sub(r"\]\((?!https?://|#)([^)]+)\)", rf"]({SITE}/blob/v{version}/\1)", found[1].strip())
    return f"""{body}

## Install

Windows, in PowerShell:
```powershell
irm https://raw.githubusercontent.com/AlienTekOrigin/Pyroclast/main/install.ps1 | iex
```
Linux:
```sh
curl -fsSL https://raw.githubusercontent.com/AlienTekOrigin/Pyroclast/main/install.sh | sh
```
Docker: `ghcr.io/alientekorigin/pyroclast:v{version}`, see [Docker]({SITE}/blob/v{version}/docs/DOCKER.md). The same commands bring an older version up to date; models, chats and settings stay."""


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    print(notes((ROOT / "CHANGELOG.md").read_text(encoding="utf8"), sys.argv[1]))
