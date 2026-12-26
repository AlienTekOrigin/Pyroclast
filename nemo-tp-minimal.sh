#!/usr/bin/env bash
# Quiet launcher skin. Engine settings are handled by nemo-tp.sh.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${1:-}" == "--preview" ]]; then
    exec python3 "$ROOT/tools/launcher_ui.py" --style minimal --preview
fi
exec python3 "$ROOT/tools/launcher_ui.py" --style minimal -- "$ROOT/nemo-tp.sh" "$@"
