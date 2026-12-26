#!/usr/bin/env bash
# Run the real-model dense-TP smoke test without directly killing the engine.
# The engine is restarted on exit, including when the smoke test fails.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
LOG=/tmp/opencode/dense-tp-smoke.log
stopped=0

restart_engine() {
    if [[ "$stopped" == 1 ]]; then
        PYROCLAST_DENSE_TP=1 PYROCLAST_TP=1 PYROCLAST_MONITOR=0 \
            "$ROOT/server-control.sh" start
    fi
}
trap restart_engine EXIT

"$ROOT/server-control.sh" stop
stopped=1
sleep 10

set +e
(
    cd "$ROOT"
    PYROCLAST_CHECK_GDP_TP="${PYROCLAST_GDP_TP:-1}" \
    PYROCLAST_HEAD_TP="${PYROCLAST_HEAD_TP:-1}" PYROCLAST_DENSE_TP=1 PYROCLAST_ROCM=/opt/rocm \
        ./target/release/pyroclast ep-smoke --gpu 0,1 --ids ep-ids.txt
) 2>&1 | tee "$LOG"
status=${PIPESTATUS[0]}
set -e
exit "$status"
