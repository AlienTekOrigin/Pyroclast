#!/usr/bin/env bash
# Monitor-inspired launcher skin. Engine settings are handled by nemo-tp.sh.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${1:-}" == "--preview" ]]; then
    exec python3 "$ROOT/tools/launcher_ui.py" --style ember --preview
fi
exec python3 "$ROOT/tools/launcher_ui.py" --style ember -- "$ROOT/nemo-tp.sh" "$@"
