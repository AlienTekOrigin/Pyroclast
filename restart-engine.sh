#!/usr/bin/env bash
# Restart the engine through the external control script, with a 10-second pause.
# Optional argument: stop (stop and pause without restarting) or restart (default).
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ACTION="${1:-restart}"

monitor_running() {
    local pid cmd
    for pid in $(pgrep -f 'tools/monitor\.py' 2>/dev/null || true); do
        [[ -d "/proc/$pid" ]] || continue
        cmd=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)
        if [[ "$cmd" == *"python3"* && "$cmd" == *"$ROOT/tools/monitor.py"* ]]; then
            return 0
        fi
    done
    return 1
}

start_monitor() {
    if monitor_running; then
        echo "Monitor is already running."
        return 0
    fi
    local log start pid
    log="${PYROCLAST_LOG:-$ROOT/nemo-tp.log}"
    start=$(stat -c %s "$log" 2>/dev/null || echo 0)
    nohup setsid env PYROCLAST_PORT="${PYROCLAST_PORT:-7878}" \
        PYROCLAST_LOG="$log" PYROCLAST_LOG_START="$start" \
        python3 "$ROOT/tools/monitor.py" --open \
        >/tmp/opencode/pyroclast-monitor.log 2>&1 </dev/null &
    pid=$!
    echo "Started monitor.py PID $pid."
}

case "$ACTION" in
    restart)
        "$ROOT/server-control.sh" stop
        sleep 10
        # The launcher is told not to open a duplicate; this script owns monitor startup.
        PYROCLAST_MONITOR=0 "$ROOT/server-control.sh" start
        start_monitor
        ;;
    stop)
        "$ROOT/server-control.sh" stop
        sleep 10
        ;;
    *)
        echo "Usage: $0 [restart|stop]" >&2
        exit 2
        ;;
esac
