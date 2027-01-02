#!/usr/bin/env bash
set -u
B=/home/nicky/Desktop/LocalAI/bench-work
OUT=${1:?out dir}
CAND=${2:-cand}
MODEL=/home/nicky/Desktop/LocalAI/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE-00001-of-00002.gguf
DRAFT=/home/nicky/Desktop/LocalAI/models/NemoChonk-MTP/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
TEXT=/home/nicky/Desktop/LocalAI/bench-076/base/fixed-text.txt
ORDER="$OUT/ab-order.log"
: > "$ORDER"
mkdir -p "$OUT"
run() {
  local tag=$1 bin=$2
  echo "START $tag $(date -Is)" >> "$ORDER"
  PYROCLAST_STAMPS=1 "$B/bench078/bins/pyroclast-$bin" bench --model "$MODEL" --draft "$DRAFT" \
    --ctx 524288 --reserve 4 --chunk 32768 --text "$TEXT" --pp 131072 --tg 256 \
    --rounds 2 --temp 0 --seed 1 > "$OUT/bench-$tag.log" 2>&1
  echo "END $tag rc=$? $(date -Is)" >> "$ORDER"
  echo "$tag done $(date +%T)"
}
run s1-base1 base; run s1-cand1 "$CAND"; run s1-cand2 "$CAND"; run s1-base2 base
run s2-base1 base; run s2-cand1 "$CAND"; run s2-cand2 "$CAND"; run s2-base2 base
echo BENCHDONE
