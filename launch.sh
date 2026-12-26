#!/bin/bash
# GPU test harness for the Pyroclast_TP clone.
#
#   ./launch.sh              synthetic two-GPU runtime checks (dist-test), no model loaded
#   ./launch.sh ep-smoke     stop the Strata server (it holds both cards), run the two-rank EP
#                            smoke test on the real NemoChonk model, then restart Strata with
#                            the command lines it was started with (even when the test fails).
#   ./launch.sh tp-gdb       same stop/restart trap, but run the two-rank TP SERVER under gdb
#                            (batch: run, bt, thread apply all bt). Send one request from
#                            another terminal to reproduce the first-contact crash; the
#                            backtrace lands in launch.log. If nothing crashes, Ctrl-C ends
#                            gdb and Strata comes back.
#
# PYROCLAST_TEST_GPUS overrides the device indices (default 0,1).
# EP_SMOKE_IDS overrides the token file for ep-smoke (default: ep-ids.txt beside this script).
set -u

root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$root" || exit 1
log="$root/launch.log"
: > "$log"

gpus=${PYROCLAST_TEST_GPUS:-0,1}
mode=${1:-dist-test}

# --- the Strata server, stopped only for ep-smoke and restarted afterwards ----
# Everything below runs in THIS shell (never inside a pipeline): the trap needs the
# captured command lines and the "restart owed" marker to survive the test run.
strata_pids() { pgrep -f 'serve\.server --engine strata' | sort -u; pgrep -f 'build-q4lite/strata --serve' | sort -u; }
strata_stopped=0          # 0: never touched; 1: stopped, restart owed; 2: restart done
strata_py=() strata_py_cwd="" strata_be=() strata_be_cwd=""

# How many of the two XTX cards (GPU[0], GPU[1]) hold over 2 GiB of VRAM.
cards_busy() {
    rocm-smi --showmeminfo vram 2>/dev/null | grep 'VRAM Total Used Memory' | head -2 | awk '{ if ($NF > 2000000000) n++ } END { print n + 0 }'
}

stop_strata() {
    local pids p cmd cwd
    pids=$(strata_pids)
    if [ -z "$pids" ]; then echo "no Strata server to stop"; return 0; fi
    for p in $pids; do
        mapfile -t -d '' cmd < "/proc/$p/cmdline" 2>/dev/null || continue
        cwd=$(readlink "/proc/$p/cwd" 2>/dev/null)
        echo "stopping pid $p (cwd $cwd): ${cmd[*]}"
        if [[ "${cmd[*]}" == *"serve.server"* ]]; then strata_py=("${cmd[@]}"); strata_py_cwd=$cwd
        else strata_be=("${cmd[@]}"); strata_be_cwd=$cwd; fi
    done
    kill $pids 2>/dev/null
    local i
    for i in $(seq 1 30); do [ -z "$(strata_pids)" ] && break; sleep 1; done
    if [ -n "$(strata_pids)" ]; then echo "not stopped in 30 s, forcing"; kill -9 $(strata_pids) 2>/dev/null; sleep 3; fi
    # both cards must be (nearly) empty before the rank engines bind them
    for i in $(seq 1 60); do [ "$(cards_busy)" = 0 ] && break; sleep 2; done
    if [ "$(cards_busy)" != 0 ]; then echo "WARNING: the cards are still not empty after 120 s"; fi
    strata_stopped=1
}

start_strata() {
    [ "$strata_stopped" = 1 ] || return 0
    strata_stopped=2 # the EXIT trap may run more than once; restart at most once
    if [ ${#strata_py[@]} -eq 0 ]; then echo "WARNING: no Strata command line was captured; start the server by hand"; return 0; fi
    echo "restarting Strata: (cd ${strata_py_cwd} && ${strata_py[*]})"
    ( cd "$strata_py_cwd" && nohup "${strata_py[@]}" >> "$root/strata-restart.log" 2>&1 & )
    local i
    for i in $(seq 1 90); do ss -tln 2>/dev/null | grep -q ':7878 ' && break; sleep 1; done
    if ss -tln 2>/dev/null | grep -q ':7878 '; then echo "port 7878 listens again"; else echo "WARNING: port 7878 does not listen after 90 s — check $root/strata-restart.log"; fi
    # the backend is a child of the python server and comes back with it; if it has not, start the captured one
    sleep 15
    if [ -z "$(pgrep -f 'build-q4lite/strata --serve')" ] && [ ${#strata_be[@]} -gt 0 ]; then
        echo "the backend did not come back on its own; starting the captured command line"
        ( cd "$strata_be_cwd" && nohup "${strata_be[@]}" >> "$root/strata-restart.log" 2>&1 & )
    fi
}

on_exit() { start_strata; }
trap on_exit EXIT
trap 'exit 130' INT TERM

# --- the test itself ----------------------------------------------------------
status=0
case "$mode" in
    dist-test)
        cargo build --release && "$root/target/release/pyroclast" dist-test --gpu "$gpus" 2>&1 | tee -a "$log"
        status=${PIPESTATUS[0]}
        ;;
    ep-smoke)
        stop_strata
        cargo build --release 2>&1 | tee -a "$log"
        if [ "${PIPESTATUS[0]}" -ne 0 ]; then status=1; else
            ids=${EP_SMOKE_IDS:-$root/ep-ids.txt}
            "$root/target/release/pyroclast" ep-smoke --gpu "$gpus" --ids "$ids" 2>&1 | tee -a "$log"
            status=${PIPESTATUS[0]}
        fi
        ;;
    tp-gdb)
        stop_strata
        cargo build --release 2>&1 | tee -a "$log"
        if [ "${PIPESTATUS[0]}" -ne 0 ]; then status=1; else
            model=${PYROCLAST_MODEL:-$root/../models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE}
            port=${PYROCLAST_PORT:-7878}
            if [ ! -d "$model" ]; then echo "no model directory at $model (set PYROCLAST_MODEL)" | tee -a "$log"; status=1; else
                echo "server starts under gdb; send the first request from ANOTHER terminal:" | tee -a "$log"
                echo "  curl -s http://127.0.0.1:$port/v1/chat/completions -H 'content-type: application/json' -d '{\"model\":\"nemo\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}],\"max_tokens\":16}'" | tee -a "$log"
                gdb -q -batch -ex "set pagination off" -ex run -ex bt -ex "thread apply all bt" \
                    --args "$root/target/release/pyroclast" serve --tp 2 --gpu "$gpus" --reserve 2 \
                    --model "$model" --port "$port" --ctx 131072 --draft off --eyes off 2>&1 | tee -a "$log"
                status=${PIPESTATUS[0]}
            fi
        fi
        ;;
    *)
        echo "unknown mode '$mode': use dist-test (default), ep-smoke or tp-gdb" | tee -a "$log"
        status=2
        ;;
esac

printf '\nlaunch.sh (%s) exited with status %s.\n' "$mode" "$status" | tee -a "$log"
printf 'Full output: %s\n' "$log" | tee -a "$log"

# A terminal launched by double-clicking the script stays open long enough to read the result.
if [[ -t 0 && -t 1 ]]; then
    printf 'Press Enter to close this terminal... '
    read -r reply || true
fi

exit "$status"