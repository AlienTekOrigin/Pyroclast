#!/usr/bin/env bash
set +e
B=/home/nicky/Desktop/LocalAI/bench-work
OUT=${1:?out dir}
BIN=${2:-$B/bench078/bins/pyroclast-cand}
SRC=$B/bench078/src
MODEL=/home/nicky/Desktop/LocalAI/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE-00001-of-00002.gguf
DRAFT=/home/nicky/Desktop/LocalAI/models/NemoChonk-MTP/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
TEXT=/home/nicky/Desktop/LocalAI/bench-076/base/fixed-text.txt
IDS=$B/bench078/fixed-5000.ids
KERNELS='nemochonk,nemochonka,nemochonki,nemochonkm,qwen4,qwen4k,qwen4k3,qwen4km,qwen4n,qwen4i,qwen4f,qwen4a,qwen4g,deepseek,deepseekm,muse,gemma,gemmax,gemmad,gemmadx,probe'
L=$B/logits
mkdir -p "$OUT" "$L"
echo "START $(date +%T)" > "$OUT/gate-order.log"
echo "CARGO TEST $(date +%T)" >> "$OUT/gate-order.log"
(cd "$SRC" && PYROCLAST_ROCM=/tmp/rocm-compat PYROCLAST_CHIPS=gfx1100 PYROCLAST_KERNELS=$KERNELS CARGO_TARGET_DIR=$B/bench078/target CARGO_BUILD_JOBS=4 cargo test --release --offline) > "$OUT/cargo-test.log" 2>&1
echo "cargo-test rc=$? $(date +%T)" >> "$OUT/gate-order.log"
{
  for t in tiles-test spill-test kv-test search-test any-test; do
    echo "### $t"; "$BIN" "$t" 2>&1; echo "### $t rc=$?"
  done
} > "$OUT/gates-gpu.log" 2>&1
echo "gpu tests done $(date +%T)" >> "$OUT/gate-order.log"
"$BIN" check --model "$MODEL" --draft "$DRAFT" --ctx 524288 --reserve 4 --chunk 32768 --text "$TEXT" --at 5000 --n 12 --park 0 > "$OUT/check.log" 2>&1
echo "check rc=$? $(date +%T)" >> "$OUT/gate-order.log"
"$BIN" same --model "$MODEL" --draft "$DRAFT" --ctx 524288 --reserve 4 --chunk 32768 --text "$TEXT" --at 900 --n 200 > "$OUT/same.log" 2>&1
echo "same rc=$? $(date +%T)" >> "$OUT/gate-order.log"
rm -f $L/cw $L/cw.prefill $L/cn $L/cn.prefill
"$BIN" logits --model "$MODEL" --draft "$DRAFT" --ctx 524288 --reserve 4 --chunk 32768 --prefill-cpu-cost 1000 --mode prefill --ids "$IDS" --from 0 --out $L/cw > "$OUT/logits-wide-cand.log" 2>&1
echo "logits wide rc=$? $(date +%T)" >> "$OUT/gate-order.log"
sha256sum $L/cw.prefill | tee "$OUT/logits-wide-sha256.txt" >> "$OUT/gate-order.log"
rm -f $L/cw.prefill $L/cw.*
"$BIN" logits --model "$MODEL" --draft "$DRAFT" --ctx 524288 --reserve 4 --chunk 2048 --prefill-cpu-cost 1000 --mode prefill --ids "$IDS" --from 0 --out $L/cn > "$OUT/logits-normal-cand.log" 2>&1
echo "logits normal rc=$? $(date +%T)" >> "$OUT/gate-order.log"
sha256sum $L/cn.prefill | tee "$OUT/logits-normal-sha256.txt" >> "$OUT/gate-order.log"
rm -f $L/cn.prefill $L/cn.*
echo "logits removed $(date +%T)"; ls -la $L >> "$OUT/gate-order.log"
"$BIN" serve --model "$MODEL" --ctx 131072 --reserve 3 --port 8083,8082 > "$OUT/server.log" 2>&1 &
SPID=$!
READY=0
for i in $(seq 1 150); do
  if ! kill -0 $SPID 2>/dev/null; then break; fi
  if curl -fsS -m 2 http://127.0.0.1:8083/health >/dev/null 2>&1; then READY=1; break; fi
  sleep 2
done
echo "server ready=$READY $(date +%T)" >> "$OUT/gate-order.log"
if [ "$READY" = 1 ]; then
  sleep 2
  python3 "$SRC/tools/server_test.py" > "$OUT/server-test.log" 2>&1
  echo "server-test rc=$? $(date +%T)" >> "$OUT/gate-order.log"
fi
kill $SPID 2>/dev/null; wait $SPID 2>/dev/null
echo "GATESDONE $(date +%T)" >> "$OUT/gate-order.log"
