#!/usr/bin/env bash
# Qwen3.8-Flash-Next (Atomic Chat, AD-4.27bpw Q4_K_M) on two GPUs, with pictures.
#
#   ./qwen-tp.sh                      # two-GPU server on port 7878
#   PYROCLAST_CTX=65536 ./qwen-tp.sh  # another context length
#   PYROCLAST_EYES= ./qwen-tp.sh      # text only
#   PYROCLAST_EYES_ON=gpu ./qwen-tp.sh  # read pictures on the first GPU instead of the processor: faster, but takes VRAM for the moment
#   PYROCLAST_DRAFT=off ./qwen-tp.sh  # without the DFlash 2 draft model (or: another draft file)
#   PYROCLAST_TP=0 ./qwen-tp.sh       # one GPU (PYROCLAST_GPU=0 or 1)
#   PYROCLAST_MONITOR=0 ./qwen-tp.sh  # without the live display (it opens by itself otherwise)
#   PYROCLAST_LEAN=0 ./qwen-tp.sh     # ignore the display's low RAM switch once (or: experts per GPU without a RAM copy)
#   PYROCLAST_FORCE=1 ./qwen-tp.sh    # start although a card is in use
#   PYROCLAST_PAGE_START=1            # set by the page in the browser (pyroclast ui) when it starts this script
#   PYROCLAST_DRY_RUN=1 ./qwen-tp.sh  # print the command, start nothing
#
# Live display (the dashboard window) for a server that already runs, e.g. after closing the window:
#   PYROCLAST_PORT=7878 python3 ~/LLM/Pyroclast_TP_rows/tools/monitor.py --open
# The port must be the server's. Without --open: the plain view in this terminal.
#
# The experimental engine copy also runs NemoChonk (nemo-tp.sh). Only one model fits at a time.
# The 36 GiB word table stays on the SSD. The mmproj file goes into RAM with the first picture.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MODELS="${PYROCLAST_MODELS:-$HOME/LLM/models}"
DIR="$MODELS/Qwen3.8-Flash-Next-GGUF"
MODEL="${PYROCLAST_MODEL:-$DIR/Qwen3.8-Flash-Next-AD-4.27bpw-Q4_K_M-M64-00001-of-00003.gguf}"
MMPROJ="${PYROCLAST_EYES-$DIR/mmproj-Qwen3.8-Flash-Next-BF16.gguf}"
EYES_ON="${PYROCLAST_EYES_ON:-cpu}"
DRAFT="${PYROCLAST_DRAFT:-$MODELS/Qwen3.8-Flash-Next-DFlash2/Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf}"
PORT="${PYROCLAST_PORT:-7878}"
BIND="${PYROCLAST_BIND:-0.0.0.0}"
CTX="${PYROCLAST_CTX:-131072}"
RESERVE="${PYROCLAST_RESERVE:-1.4}"
TP="${PYROCLAST_TP:-1}"
GPU="${PYROCLAST_GPU:-0}"
TP_GPUS="${PYROCLAST_TP_GPUS:-0,1}"
LOG="${PYROCLAST_LOG:-$ROOT/qwen-tp.log}"
cd "$ROOT"

hold_open() {
  local status=$1
  echo
  echo "Pyroclast Qwen launcher exited (status $status)." >&2
  if [[ -t 0 ]]; then
    echo "Press Enter to close the window." >&2
    read -r _ || true
  fi
  exit "$status"
}
fail() { echo "ERROR: $*" >&2; hold_open 1; }

[[ "$TP" == 0 || "$TP" == 1 ]] || fail "PYROCLAST_TP is 1 (two GPUs) or 0 (one)."
[[ -x target/release/pyroclast ]] || fail "no engine in $ROOT. Build it: PYROCLAST_CHIPS=gfx1100 cargo build --release"
for i in 1 2 3; do
  shard="${MODEL/-00001-of-00003/-0000$i-of-00003}"
  [[ -f "$shard" ]] || fail "model file is missing: $shard"
done

# Low RAM mode: the live display writes or removes this file. It holds how many experts of both GPUs together get no copy in RAM.
if [[ "$TP" == 1 && -e .low-ram-mode ]]; then
  lean="$(tr -cd '0-9' < .low-ram-mode | cut -c1-5)"
  export PYROCLAST_LEAN="${PYROCLAST_LEAN:-$(( 10#${lean:-1000} / 2 ))}"
fi

eyes=off
if [[ -n "$MMPROJ" && -f "$MMPROJ" ]]; then eyes="$MMPROJ"
elif [[ -n "$MMPROJ" ]]; then echo "WARNING: no picture reader at $MMPROJ; starting text-only." >&2; fi

# The draft model guesses ahead; the engine checks every guess, so it changes the speed and never the text.
if [[ "$TP" == 0 ]]; then DRAFT=off   # the draft model needs both GPUs
elif [[ "$DRAFT" != off && ! -f "$DRAFT" ]]; then echo "WARNING: no draft model at $DRAFT; starting without." >&2; DRAFT=off; fi

args=(serve)
if [[ "$TP" == 1 ]]; then args+=(--tp 2 --gpu "$TP_GPUS"); else args+=(--gpu "$GPU"); fi
args+=(--reserve "$RESERVE" --model "$MODEL" --port "$PORT" --bind "$BIND" --ctx "$CTX" --draft "$DRAFT" --eyes "$eyes" --eyes-on "$EYES_ON")
args+=(--bar "${PYROCLAST_BAR:-0.2}")   # how likely all guesses of a pass together must be, 0 to 1
# How much slower than estimated the processor counts while a prompt is read: up to the first number, and the second per 1024 tokens.
# Measured on two RX 7900 XTX with prompts split by rows (PYROCLAST_ROWS=0 turns that off; then 100 and 12 are best).
args+=(--prefill-cpu-cost "${PYROCLAST_CPU_COST:-20}" --prefill-cpu-cost-1k "${PYROCLAST_CPU_COST_1K:-8}")

if [[ "${PYROCLAST_DRY_RUN:-0}" == 1 ]]; then
  echo "tp=$TP lean=${PYROCLAST_LEAN:-0} log=$LOG"
  printf 'command:'; printf ' %q' ./target/release/pyroclast "${args[@]}"; printf '\n'
  exit 0
fi

# Never load a full-size model onto a card that something else fills.
check_gpu_free() {
  local id=$1 pci d used
  pci="$(rocm-smi --showbus 2>/dev/null | awk -v id="GPU[$id]" '$1 == id { print tolower($NF); exit }')"
  [[ -n "$pci" ]] || { echo "ERROR: could not find GPU $id." >&2; return 1; }
  for d in /sys/class/drm/renderD*/device; do
    [[ "$(readlink -f "$d")" == *"$pci"* ]] || continue
    used=$(cat "$d/mem_info_vram_used" 2>/dev/null || echo 0)
    (( used <= 2*1024*1024*1024 )) || { echo "ERROR: GPU $id has $((used/1048576)) MiB of VRAM in use." >&2; return 1; }
    return 0
  done
  echo "ERROR: no graphics device matches GPU $id ($pci)." >&2; return 1
}
if [[ "${PYROCLAST_FORCE:-0}" != 1 ]]; then
  if [[ "$TP" == 1 ]]; then cards="${TP_GPUS//,/ }"; else cards="$GPU"; fi
  for id in $cards; do
    # The page has just ended another engine: its memory may take a moment to come back.
    if [[ "${PYROCLAST_PAGE_START:-0}" == 1 ]]; then for _ in $(seq 40); do check_gpu_free "$id" 2>/dev/null && break; sleep .5; done; fi
    check_gpu_free "$id" || fail "stop the other engine first, or set PYROCLAST_FORCE=1."
  done
fi

[[ -d /opt/rocm ]] && export PYROCLAST_ROCM="${PYROCLAST_ROCM:-/opt/rocm}"

echo "To open the live display again: PYROCLAST_PORT=${PORT%%,*} python3 $ROOT/tools/monitor.py --open" >&2
if [[ "${PYROCLAST_MONITOR:-1}" != 0 ]]; then
  if ! python3 -c 'import psutil' >/dev/null 2>&1; then
    echo "WARNING: the live display needs psutil (python3-psutil)." >&2
  elif [[ -z "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]]; then
    echo "No desktop here. Live display in a terminal: PYROCLAST_PORT=${PORT%%,*} python3 $ROOT/tools/monitor.py" >&2
  else
    PYROCLAST_PORT="${PORT%%,*}" PYROCLAST_LOG="$LOG" PYROCLAST_LOG_START="$(stat -c %s -- "$LOG" 2>/dev/null || echo 0)" \
      python3 "$ROOT/tools/monitor.py" --open &
  fi
fi

status=0
echo $'\n'"===== launch $(date '+%Y-%m-%d %H:%M:%S') Qwen3.8-Flash-Next AD-Q4_K_M tp=$TP lean=${PYROCLAST_LEAN:-0} reserve=$RESERVE port=$PORT ctx=$CTX bind=$BIND eyes=$eyes eyes-on=$EYES_ON draft=$DRAFT =====" >> "$LOG"
if [[ "${PYROCLAST_PAGE_START:-0}" == 1 ]]; then
  # Started by the page in the browser: this process becomes the engine, with the page's settings ("$@") after those above.
  # The page reads logs/engine.log, which is our output; the live display reads $LOG.
  exec ./target/release/pyroclast "${args[@]}" "$@" > >(exec tee -a "$LOG") 2> >(exec tee -a "$LOG" >&2)
fi
./target/release/pyroclast "${args[@]}" 2>&1 | tee -a "$LOG" || status=$?
hold_open "$status"
