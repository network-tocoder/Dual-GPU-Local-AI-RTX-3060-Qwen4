#!/usr/bin/env bash
# Extra test: Strata on ONE card with its own Compact build (default drafting on). Run after the main reruns.
cd "$(dirname "$0")/.."; source config.env
export PATH="$HOME/.local/bin:$HOME/.strata/bin:$PATH"
LOG="$WORK/logs/strata_compact.log"
for CTX in 96k 64k; do
  echo "starting Strata Compact, context $CTX (first start downloads the build)"
  CUDA_VISIBLE_DEVICES=0 nohup strata launch --family qwen4-35b-a3b --model Compact --context $CTX --parallel 3 \
       --gpu 0 --port 8090 --yes --no-tui > "$LOG" 2>&1 &
  PID=$!
  for i in $(seq 1 360); do      # up to 30 min, includes the download
    curl -sf http://127.0.0.1:8090/v1/models >/dev/null && break
    kill -0 $PID 2>/dev/null || break
    sleep 5
  done
  if curl -sf http://127.0.0.1:8090/v1/models >/dev/null; then
    python3 tools/measure.py strata_compact 8090
    kill $PID; pkill -f "strata" ; sleep 5
    python3 report.py > /dev/null && echo "added to results/summary.md"
    exit 0
  fi
  echo "context $CTX did not start: $(tail -2 "$LOG" | tr '\n' ' ')"
  pkill -f "strata"; sleep 5
done
echo "Strata Compact did not start; see $LOG"
