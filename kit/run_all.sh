#!/usr/bin/env bash
# Unattended: setup, full test matrix, report. Start it and walk away:
#   nohup bash run_all.sh > run.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")"; source config.env
bash setup.sh || { echo "SETUP FAILED - see $WORK/logs/setup.log"; exit 1; }
python3 runner.py --model "$(cat "$WORK/model_path.txt")" --server "$WORK/llama.cpp/build/bin/llama-server"
IK="$WORK/ik_llama.cpp/build/bin/llama-server"
if [ "${BUILD_IK:-0}" = "1" ] && [ -x "$IK" ]; then
  python3 runner.py --model "$(cat "$WORK/model_path.txt")" --server "$IK" --prefix ik_ --only single,layer,row,graph,two_engines
fi
AV="$WORK/avalon/build/bin/llama-server"
if [ "${BUILD_AVALON:-0}" = "1" ] && [ -x "$AV" ]; then
  python3 runner.py --model "$(cat "$WORK/model_path.txt")" --server "$AV" --prefix avalon_ --only single,layer,two_engines
fi
python3 report.py
cd "$WORK" && tar czf results.tgz results logs && echo "ALL DONE -> $WORK/results.tgz"
