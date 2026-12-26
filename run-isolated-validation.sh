#!/usr/bin/env bash
# Run the isolated TP benchmark and external server tests, then restore the live server.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DENSE_TP="${PYROCLAST_DENSE_TP:-1}"
LOG="/tmp/opencode/pyrodecode-${DENSE_TP}-isolated.log"
stopped=0

restart_engine() {
    if [[ "$stopped" == 1 ]]; then
        PYROCLAST_DENSE_TP="$DENSE_TP" PYROCLAST_TP=1 \
            "$ROOT/restart-engine.sh" restart
    fi
}
trap restart_engine EXIT

"$ROOT/server-control.sh" stop
stopped=1
sleep 10

set +e
(
    cd /tmp/opencode
    PYROCLAST_DENSE_TP="$DENSE_TP" PYROCLAST_TP=1 PYROCLAST_ROCM=/opt/rocm \
        python3 /tmp/opencode/pyrodecode.py tp
) 2>&1 | tee "$LOG"
status=${PIPESTATUS[0]}
set -e
exit "$status"
