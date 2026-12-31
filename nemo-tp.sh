#!/usr/bin/env bash
# NemoChonk MXFP4 launcher: two GPUs with MTP by default.
#
#   ./nemo-tp.sh                         # two-rank EP server with replicated MTP
#   PYROCLAST_DRAFT=off ./nemo-tp.sh     # target only
#   PYROCLAST_MODEL=PATH ./nemo-tp.sh    # another NemoChonk GGUF, or its folder; two ranks need MXFP4 experts, matrices may have any format
#   PYROCLAST_KV=nvfp4 ./nemo-tp.sh      # keys and values in 4 bits: 2.4 times the context per GiB, not exact
#   PYROCLAST_HEAD_TP=0 ./nemo-tp.sh   # replicate the output projection
#   PYROCLAST_GDP_TP=0 ./nemo-tp.sh    # replicate linear attention during prefill
#   PYROCLAST_SHARED_TP=0 ./nemo-tp.sh # replicate shared experts during prefill
#   PYROCLAST_EXPERT_TAILS=0 ./nemo-tp.sh  # use one expert tile size per chunk
#   PYROCLAST_SLOTS=4 ./nemo-tp.sh      # up to four chats at once on both GPUs (subagents); each one writes slower
#   PYROCLAST_TP=0 ./nemo-tp.sh          # single-GPU fallback
#   PYROCLAST_MONITOR=0 ./nemo-tp.sh     # skip the live display
#   PYROCLAST_LEAN=0 ./nemo-tp.sh        # ignore the display's low RAM switch once (or: experts per GPU without a RAM copy)
#   PYROCLAST_PAGE_START=1               # set by the page in the browser (pyroclast ui) when it starts this script
#   PYROCLAST_DRY_RUN=1 ./nemo-tp.sh     # print the arguments, start nothing
#
# Two GPUs use 262144 context, one GPU 131072; both have a LAN listener on 7878. Distributed
# mode uses NemoChonk-MTP by default and refuses to start on a card that is already
# occupied — both cards of the pair, unless PYROCLAST_FORCE=1.  Pictures work in both
# modes: the mmproj file goes into host RAM with the first picture, and Pyroclast borrows
# VRAM only while reading one; PYROCLAST_EYES= starts text-only.
#
# The two-rank mode is the M1c-validated expert parallel exchange (docs/
# NEMOCHONK_TP_PLAN.md): the ranks' logits are bitwise equal and follow the
# single-GPU reference within tolerance.  Every sampled token is still compared
# across the ranks before the server uses it; a mismatch ends the process.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO="${PYROCLAST_REPO:-$SCRIPT_DIR}"
MODELS="${PYROCLAST_MODELS:-$HOME/LLM/models}"
PORT="${PYROCLAST_PORT:-7878}"
BIND="${PYROCLAST_BIND:-0.0.0.0}"
GPU="${PYROCLAST_GPU:-0}"
TP_GPUS="${PYROCLAST_TP_GPUS:-0,1}"
RESERVE="${PYROCLAST_RESERVE:-1.4}"
TP="${PYROCLAST_TP:-1}"
if [[ "$TP" == "1" ]]; then CTX="${PYROCLAST_CTX:-262144}"; else CTX="${PYROCLAST_CTX:-131072}"; fi
# Enable dense-layer tensor parallelism by default; PYROCLAST_DENSE_TP=0 disables it.
export PYROCLAST_DENSE_TP="${PYROCLAST_DENSE_TP:-1}"
export PYROCLAST_HEAD_TP="${PYROCLAST_HEAD_TP:-1}"
export PYROCLAST_GDP_TP="${PYROCLAST_GDP_TP:-1}"
export PYROCLAST_SHARED_TP="${PYROCLAST_SHARED_TP:-1}"
export PYROCLAST_EXPERT_TAILS="${PYROCLAST_EXPERT_TAILS:-1}"
FALLBACK="${PYROCLAST_FALLBACK:-0}"
DRY_RUN="${PYROCLAST_DRY_RUN:-0}"
LOG="${PYROCLAST_LOG:-$SCRIPT_DIR/nemo-tp.log}"
MODEL_NAME="NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE"
MODEL_DIR="$MODELS/$MODEL_NAME"
MODEL="${PYROCLAST_MODEL:-$MODEL_DIR}"
KV="${PYROCLAST_KV:-f16}"
MMPROJ="${PYROCLAST_EYES-$MODELS/NemoChonk-llama/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf}"

cd "$REPO"

hold_open() {
  local status=$1
  echo
  echo "Pyroclast NemoChonk TP launcher exited (status $status)." >&2
  if [[ -t 0 ]]; then
    echo "Press Enter to close the window." >&2
    read -r _ || true
  fi
  exit "$status"
}

if [[ "$TP" != "0" && "$TP" != "1" ]]; then
  echo "ERROR: PYROCLAST_TP expects 0 (single GPU) or 1 (distributed request)." >&2
  hold_open 2
fi
if [[ "$FALLBACK" != "0" && "$FALLBACK" != "1" ]]; then
  echo "ERROR: PYROCLAST_FALLBACK expects 0 or 1." >&2
  hold_open 2
fi
if [[ "$KV" != "f16" && "$KV" != "nvfp4" ]]; then
  echo "ERROR: PYROCLAST_KV expects f16 or nvfp4." >&2
  hold_open 2
fi
if [[ "$DRY_RUN" != "0" && "$DRY_RUN" != "1" ]]; then
  echo "ERROR: PYROCLAST_DRY_RUN expects 0 or 1." >&2
  hold_open 2
fi

# Distributed mode is the request that matters: TP=1 without FALLBACK=1 starts
# the two-rank server; with FALLBACK=1 it is the single-GPU engine, loudly.
TP_MODE=0
if [[ "$TP" == "1" && "$FALLBACK" != "1" ]]; then
  TP_MODE=1
fi

# Low RAM mode: the live display creates or removes this file. It holds how many experts of both GPUs together get no copy in RAM.
# Only the two-rank engine knows the mode.
if [[ "$TP_MODE" == "1" && -e "$SCRIPT_DIR/.low-ram-mode" ]]; then
  lean="$(tr -cd '0-9' < "$SCRIPT_DIR/.low-ram-mode" | cut -c1-5)"
  export PYROCLAST_LEAN="${PYROCLAST_LEAN:-$(( 10#${lean:-3000} / 2 ))}"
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
# for picture reading.  An absent projector is a text-only fallback, not a
# reason to silently change the model or the distributed settings.  Distributed
# mode reads pictures on the first GPU for both.
eyes_args=(--eyes off)
if [[ -n "$MMPROJ" && -f "$MMPROJ" ]]; then
  eyes_args=(--eyes "$MMPROJ")
elif [[ -n "$MMPROJ" ]]; then
  echo "WARNING: mmproj not found at $MMPROJ; starting text-only." >&2
fi

if [[ "$TP_MODE" == "1" ]]; then
  draft="${PYROCLAST_DRAFT:-$MODELS/NemoChonk-MTP}"
  if [[ "$draft" != off && ! -r "$draft" ]]; then
    echo "ERROR: cannot read MTP head: $draft (set PYROCLAST_DRAFT=off to disable)" >&2
    hold_open 1
  fi
  args=(
    serve
    --tp 2
    --gpu "$TP_GPUS"
    --reserve "$RESERVE"
    --model "$MODEL"
    --port "$PORT"
    --bind "$BIND"
    --ctx "$CTX"
    --kv "$KV"
    --draft "$draft"
    --slots "${PYROCLAST_SLOTS:-1}"
    "${eyes_args[@]}"
  )
else
  args=(
    serve
    --gpu "$GPU"
    --reserve "$RESERVE"
    --model "$MODEL"
    --port "$PORT"
    --bind "$BIND"
    --ctx "$CTX"
    --kv "$KV"
    --draft off
    "${eyes_args[@]}"
  )
fi

if [[ "$DRY_RUN" == "1" ]]; then
  if [[ "$TP_MODE" == "1" ]]; then
    printf 'mode=distributed-tp tp=1 dense_tp=%s head_tp=%s gdp_tp=%s shared_tp=%s lean=%s gpus=%s port=%s bind=%s ctx=%s kv=%s draft=%s eyes=%s\n' \
      "$PYROCLAST_DENSE_TP" "$PYROCLAST_HEAD_TP" "$PYROCLAST_GDP_TP" "$PYROCLAST_SHARED_TP" "${PYROCLAST_LEAN:-0}" "$TP_GPUS" "$PORT" "$BIND" "$CTX" "$KV" "$draft" "${eyes_args[1]}"
  else
    printf 'mode=single-gpu-fallback tp=%s gpu=%s port=%s bind=%s ctx=%s kv=%s draft=off mmproj=%s\n' \
      "$TP" "$GPU" "$PORT" "$BIND" "$CTX" "$KV" "${MMPROJ:-off}"
  fi
  printf 'command:'
  printf ' %q' ./target/release/pyroclast "${args[@]}"
  printf '\n'
  exit 0
fi

# Do not start a full-size engine on a card that is already occupied.  In
# distributed mode every card of the pair must be free; the checks and the
# PYROCLAST_FORCE=1 escape apply to both modes.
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
  if [[ "$TP_MODE" == "1" ]]; then
    IFS=',' read -ra TP_LIST <<< "$TP_GPUS"
    for id in "${TP_LIST[@]}"; do
      # The page has just ended another engine: its memory may take a moment to come back.
      if [[ "${PYROCLAST_PAGE_START:-0}" == 1 ]]; then for _ in $(seq 40); do check_gpu_free "$id" 2>/dev/null && break; sleep .5; done; fi
      if ! check_gpu_free "$id"; then
        echo "Stop the other engine first, or set PYROCLAST_FORCE=1 to launch anyway." >&2
        hold_open 1
      fi
    done
  else
    check_gpu_free "$GPU" "${PYROCLAST_GPU_PCI:-}" || hold_open 1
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
  if [[ "$TP_MODE" == "1" ]]; then
    echo "===== launch $(date '+%Y-%m-%d %H:%M:%S') $(basename "$MODEL" .gguf) kv=$KV mode=distributed-tp tp=1 dense_tp=$PYROCLAST_DENSE_TP head_tp=$PYROCLAST_HEAD_TP gdp_tp=$PYROCLAST_GDP_TP shared_tp=$PYROCLAST_SHARED_TP lean=${PYROCLAST_LEAN:-0} gpus=$TP_GPUS reserve=$RESERVE port=$PORT ctx=$CTX bind=$BIND eyes=${eyes_args[1]} draft=$draft ====="
  else
    echo "===== launch $(date '+%Y-%m-%d %H:%M:%S') $(basename "$MODEL" .gguf) kv=$KV mode=single-gpu-fallback tp=$TP gpu=$GPU reserve=$RESERVE port=$PORT ctx=$CTX bind=$BIND mmproj=${MMPROJ:-off}(host-RAM) draft=off ====="
  fi
} >> "$LOG"
if [[ "${PYROCLAST_PAGE_START:-0}" == 1 ]]; then
  # Started by the page in the browser: this process becomes the engine, with the page's settings ("$@") after those above.
  # The page reads logs/engine.log, which is our output; the live display reads $LOG.
  exec ./target/release/pyroclast "${args[@]}" "$@" > >(exec tee -a "$LOG") 2> >(exec tee -a "$LOG" >&2)
fi
./target/release/pyroclast "${args[@]}" 2>&1 | tee -a "$LOG" || status=$?
hold_open "$status"
