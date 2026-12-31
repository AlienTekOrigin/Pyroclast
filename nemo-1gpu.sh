#!/usr/bin/env bash
# NemoChonk MXFP4 launcher: one GPU, with MTP and vision. One-card copy of nemo-tp.sh.
#
#   ./nemo-1gpu.sh                         # GPU 0
#   PYROCLAST_GPU=1 ./nemo-1gpu.sh         # the other card
#   PYROCLAST_DRAFT=off ./nemo-1gpu.sh     # without MTP
#   PYROCLAST_MODEL=PATH ./nemo-1gpu.sh    # another NemoChonk GGUF, or its folder
#   PYROCLAST_CTX=32768 ./nemo-1gpu.sh     # smaller context (default 131072)
#   PYROCLAST_KV=nvfp4 ./nemo-1gpu.sh      # keys and values in 4 bits: 2.4 times the context per GiB, not exact
#   PYROCLAST_SLOTS=4 ./nemo-1gpu.sh       # up to four chats at once (subagents); each one writes slower
#   PYROCLAST_EYES= ./nemo-1gpu.sh         # text-only
#   PYROCLAST_MONITOR=0 ./nemo-1gpu.sh     # skip the live display
#   PYROCLAST_FORCE=1 ./nemo-1gpu.sh       # start even if the card is occupied
#   PYROCLAST_PAGE_START=1                 # set by the page in the browser (pyroclast ui) when it starts this script
#   PYROCLAST_DRY_RUN=1 ./nemo-1gpu.sh     # print the arguments, start nothing
#
# Listens on the LAN on port 7878. Only the chosen card has to be free.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO="${PYROCLAST_REPO:-$SCRIPT_DIR}"
MODELS="${PYROCLAST_MODELS:-$HOME/LLM/models}"
PORT="${PYROCLAST_PORT:-7878}"
BIND="${PYROCLAST_BIND:-0.0.0.0}"
CTX="${PYROCLAST_CTX:-131072}"
GPU="${PYROCLAST_GPU:-0}"
RESERVE="${PYROCLAST_RESERVE:-1.4}"
SLOTS="${PYROCLAST_SLOTS:-1}"
DRY_RUN="${PYROCLAST_DRY_RUN:-0}"
LOG="${PYROCLAST_LOG:-$SCRIPT_DIR/nemo-1gpu.log}"
MODEL_NAME="NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE"
MODEL_DIR="$MODELS/$MODEL_NAME"
MODEL="${PYROCLAST_MODEL:-$MODEL_DIR}"
KV="${PYROCLAST_KV:-f16}"
MMPROJ="${PYROCLAST_EYES-$MODELS/NemoChonk-llama/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf}"

cd "$REPO"

hold_open() {
  local status=$1
  echo
  echo "Pyroclast NemoChonk 1-GPU launcher exited (status $status)." >&2
  if [[ -t 0 ]]; then
    echo "Press Enter to close the window." >&2
    read -r _ || true
  fi
  exit "$status"
}

if [[ "$KV" != "f16" && "$KV" != "nvfp4" ]]; then
  echo "ERROR: PYROCLAST_KV expects f16 or nvfp4." >&2
  hold_open 2
fi
if [[ "$DRY_RUN" != "0" && "$DRY_RUN" != "1" ]]; then
  echo "ERROR: PYROCLAST_DRY_RUN expects 0 or 1." >&2
  hold_open 2
fi

if [[ ! -x target/release/pyroclast ]]; then
  echo "ERROR: target/release/pyroclast not found in $REPO." >&2
  echo "Build it first: cd $REPO && PYROCLAST_CHIPS=gfx1100 cargo build --release" >&2
  hold_open 1
fi
if [[ "$MODEL" != "$MODEL_DIR" ]]; then
  if [[ ! -r "$MODEL" ]]; then
    echo "ERROR: cannot read the model: $MODEL" >&2
    hold_open 1
  fi
elif [[ ! -f "$MODEL/$MODEL_NAME-00001-of-00002.gguf" || ! -f "$MODEL/$MODEL_NAME-00002-of-00002.gguf" ]]; then
  echo "ERROR: both MXFP4 model shards are required under: $MODEL" >&2
  echo "Download them first with: ~/LLM/download-nemochonk-mxfp4.sh" >&2
  hold_open 1
fi

# Pyroclast keeps the projector in page-locked host RAM and borrows VRAM only
# for picture reading.  Without a projector it starts text-only.
eyes_args=(--eyes off)
if [[ -n "$MMPROJ" && -f "$MMPROJ" ]]; then
  eyes_args=(--eyes "$MMPROJ")
elif [[ -n "$MMPROJ" ]]; then
  echo "WARNING: mmproj not found at $MMPROJ; starting text-only." >&2
fi

draft="${PYROCLAST_DRAFT:-$MODELS/NemoChonk-MTP}"
if [[ "$draft" != off && ! -r "$draft" ]]; then
  echo "ERROR: cannot read MTP head: $draft (set PYROCLAST_DRAFT=off to disable)" >&2
  hold_open 1
fi
args=(
  serve
  --gpu "$GPU"
  --reserve "$RESERVE"
  --model "$MODEL"
  --port "$PORT"
  --bind "$BIND"
  --ctx "$CTX"
  --kv "$KV"
  --slots "$SLOTS"
  --draft "$draft"
  "${eyes_args[@]}"
)

if [[ "$DRY_RUN" == "1" ]]; then
  printf 'mode=single-gpu gpu=%s port=%s bind=%s ctx=%s kv=%s slots=%s draft=%s eyes=%s\n' \
    "$GPU" "$PORT" "$BIND" "$CTX" "$KV" "$SLOTS" "$draft" "${eyes_args[1]}"
  printf 'command:'
  printf ' %q' ./target/release/pyroclast "${args[@]}"
  printf '\n'
  exit 0
fi

# Do not start a full-size engine on a card that is already occupied,
# unless PYROCLAST_FORCE=1.
check_gpu_free() {
  local id=$1 pci=${2:-} found=0 total used d
  if [[ -z "$pci" ]]; then
    pci="$(rocm-smi --showbus 2>/dev/null | awk -v id="GPU[$id]" '$1 == id { print $NF; exit }')"
  fi
  pci="${pci,,}"
  if [[ -z "$pci" ]]; then
    echo "ERROR: could not identify GPU $id; set PYROCLAST_GPU_PCI to its PCI bus ID." >&2
    return 1
  fi
  for d in /sys/class/drm/renderD*/device; do
    [[ -e "$d" ]] || continue
    [[ "$(readlink -f "$d")" == *"$pci"* ]] || continue
    found=1
    total=$(cat "$d/mem_info_vram_total" 2>/dev/null || echo 0)
    used=$(cat "$d/mem_info_vram_used" 2>/dev/null || echo 0)
    (( total > 16*1024*1024*1024 )) || continue
    if (( used > 2*1024*1024*1024 )); then
      echo "ERROR: GPU $id has $((used/1048576)) MiB of VRAM in use." >&2
      return 1
    fi
  done
  if (( ! found )); then
    echo "ERROR: no DRM device matches GPU $id (PCI $pci)." >&2
    return 1
  fi
}

if [[ "${PYROCLAST_FORCE:-0}" != 1 ]]; then
  # The page has just ended another engine: its memory may take a moment to come back.
  if [[ "${PYROCLAST_PAGE_START:-0}" == 1 ]]; then for _ in $(seq 40); do check_gpu_free "$GPU" "${PYROCLAST_GPU_PCI:-}" 2>/dev/null && break; sleep .5; done; fi
  if ! check_gpu_free "$GPU" "${PYROCLAST_GPU_PCI:-}"; then
    echo "Stop the other engine first, or set PYROCLAST_FORCE=1 to launch anyway." >&2
    hold_open 1
  fi
fi

if [[ -d /opt/rocm ]]; then
  export PYROCLAST_ROCM="${PYROCLAST_ROCM:-/opt/rocm}"
fi

# The monitor reads the same port as the server.  PYROCLAST_MONITOR=0 disables it.
if [[ "${PYROCLAST_MONITOR:-1}" != "0" ]]; then
  if [[ ! -f "$REPO/tools/monitor.py" ]]; then
    echo "WARNING: monitor not found at $REPO/tools/monitor.py." >&2
  elif ! python3 -c 'import psutil' >/dev/null 2>&1; then
    echo "WARNING: the live display needs psutil (python3-psutil)." >&2
  elif [[ -z "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]]; then
    echo "Live display: PYROCLAST_PORT=$PORT python3 $REPO/tools/monitor.py" >&2
  else
    echo "Opening the Pyroclast live display on port $PORT..." >&2
    # Ignore previous sessions in the append-only server log.
    PYROCLAST_PORT="${PORT%%,*}" PYROCLAST_LOG="$LOG" \
      PYROCLAST_LOG_START="$(stat -c %s -- "$LOG" 2>/dev/null || echo 0)" \
      python3 "$REPO/tools/monitor.py" --open &
  fi
fi

status=0
{
  echo
  echo "===== launch $(date '+%Y-%m-%d %H:%M:%S') $(basename "$MODEL" .gguf) kv=$KV mode=single-gpu gpu=$GPU reserve=$RESERVE port=$PORT ctx=$CTX bind=$BIND eyes=${eyes_args[1]} draft=$draft ====="
} >> "$LOG"
if [[ "${PYROCLAST_PAGE_START:-0}" == 1 ]]; then
  # Started by the page in the browser: this process becomes the engine, with the page's settings ("$@") after those above.
  # The page reads logs/engine.log, which is our output; the live display reads $LOG.
  exec ./target/release/pyroclast "${args[@]}" "$@" > >(exec tee -a "$LOG") 2> >(exec tee -a "$LOG" >&2)
fi
./target/release/pyroclast "${args[@]}" 2>&1 | tee -a "$LOG" || status=$?
hold_open "$status"
