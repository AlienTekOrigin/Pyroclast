#!/usr/bin/env bash
# Manage the Pyroclast server without requiring the engine or its API to be running.
# Usage: ./server-control.sh {status|stop|start|restart}
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PORT="${PYROCLAST_PORT:-7878}"
STATE_DIR="${PYROCLAST_CONTROL_STATE_DIR:-/tmp/opencode}"
PID_FILE="$STATE_DIR/pyroclast-$PORT.pid"
LOG="${PYROCLAST_LOG:-$ROOT/qwen-tp.log}"
ACTION="${1:-status}"

mkdir -p "$STATE_DIR"
exec 9>"$STATE_DIR/pyroclast-$PORT.lock"
# Do not let an inherited descriptor from an older launcher block management.
flock -n 9 || true

# Find only the engine belonging to this checkout and port. Other launchers or
# engines must not be killed by a broad pgrep/pkill pattern.
find_engine() {
    local pid cwd cmd state
    for pid in $(pgrep -x pyroclast 2>/dev/null || true); do
        [[ -d "/proc/$pid" ]] || continue
        state=$(ps -o stat= -p "$pid" 2>/dev/null | awk '{print $1}')
        [[ "$state" == Z* ]] && continue
        cwd=$(readlink "/proc/$pid/cwd" 2>/dev/null || true)
        [[ "$cwd" == "$ROOT" ]] || continue
        cmd=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)
        [[ "$cmd" == *" serve "* ]] || continue
        [[ "$cmd" =~ --port[[:space:]]+${PORT}([[:space:]]|$) ]] || continue
        printf '%s\n' "$pid"
        return 0
    done
    return 1
}

# Prefer the engine's process group: it includes the launcher, monitor and tee.
# The PID file covers a launcher that is still starting or has no engine yet.
find_pgid() {
    local pid pgid cmd
    if pid=$(find_engine); then
        pgid=$(ps -o pgid= -p "$pid" 2>/dev/null | awk '{print $1}')
        [[ "$pgid" =~ ^[0-9]+$ ]] || return 1
        printf '%s\n' "$pgid"
        return 0
    fi
    if [[ -r "$PID_FILE" ]]; then
        read -r pid < "$PID_FILE" || true
        if [[ "$pid" =~ ^[0-9]+$ ]] && [[ -d "/proc/$pid" ]]; then
            cmd=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)
            if [[ "$cmd" == *"qwen-tp.sh"* ]]; then
                pgid=$(ps -o pgid= -p "$pid" 2>/dev/null | awk '{print $1}')
                [[ "$pgid" =~ ^[0-9]+$ ]] || return 1
                printf '%s\n' "$pgid"
                return 0
            fi
        fi
    fi
    return 1
}

stop_server() {
    local pgid own_pgid i
    if ! pgid=$(find_pgid); then
        rm -f "$PID_FILE"
        echo "No Pyroclast server is running on port $PORT."
        return 0
    fi
    own_pgid=$(ps -o pgid= -p $$ | awk '{print $1}')
    if [[ "$pgid" == "$own_pgid" ]]; then
        echo "Refusing to stop our own process group ($pgid)." >&2
        return 1
    fi
    echo "Stopping Pyroclast process group $pgid on port $PORT."
    kill -TERM -- "-$pgid" 2>/dev/null || true
    for i in $(seq 1 30); do
        if ! kill -0 -- "-$pgid" 2>/dev/null; then
            break
        fi
        sleep 1
    done
    if kill -0 -- "-$pgid" 2>/dev/null; then
        echo "Process group $pgid did not exit; sending SIGKILL."
        kill -KILL -- "-$pgid" 2>/dev/null || true
    fi
    rm -f "$PID_FILE"
    echo "Pyroclast server stopped."
}

start_server() {
    local pid
    if pgid=$(find_pgid); then
        echo "Pyroclast is already running on port $PORT (process group $pgid)."
        return 0
    fi
    rm -f "$PID_FILE"
    # A new session keeps the launcher and all its children in a group that the
    # control script can stop without signalling the calling terminal.
    nohup setsid "$ROOT/qwen-tp.sh" >>"$LOG" 2>&1 </dev/null 9>&- &
    pid=$!
    printf '%s\n' "$pid" > "$PID_FILE"
    echo "Started Pyroclast launcher PID $pid on port $PORT."
    echo "Log: $LOG"
}

case "$ACTION" in
    status)
        if pgid=$(find_pgid); then
            echo "Pyroclast is running on port $PORT (process group $pgid)."
            if pid=$(find_engine); then
                echo "Engine PID: $pid"
            fi
        else
            echo "Pyroclast is not running on port $PORT."
        fi
        ;;
    stop)
        stop_server
        ;;
    start)
        start_server
        ;;
    restart)
        stop_server
        start_server
        ;;
    *)
        echo "Usage: $0 {status|stop|start|restart}" >&2
        exit 2
        ;;
esac
