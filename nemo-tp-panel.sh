#!/usr/bin/env bash
# Compact panel launcher skin. Engine settings are handled by nemo-tp.sh.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${1:-}" == "--preview" ]]; then
    exec python3 "$ROOT/tools/launcher_ui.py" --style panel --preview
fi
exec python3 "$ROOT/tools/launcher_ui.py" --style panel -- "$ROOT/nemo-tp.sh" "$@"
