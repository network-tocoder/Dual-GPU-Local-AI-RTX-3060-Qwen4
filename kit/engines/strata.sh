#!/usr/bin/env bash
# Strata hook. Runs the same Unsloth GGUF as llama.cpp (Strata's Qwen4 engine accepts Unsloth GGUF files).
# Strata's launch flags change between releases: its help text is saved to logs/strata_help.txt on the
# first run, and every attempt is logged, so a wrong flag shows up as a recorded failure, not a stopped run.
ACTION=$1; GPUS=$2; PORT=$3
source "$(dirname "$0")/../config.env"
LOG="$WORK/logs/strata_${GPUS/,/_}.log"; PIDFILE=/tmp/strata.pid
export PATH="$HOME/.local/bin:$HOME/.strata/bin:$PATH"
case "$ACTION" in
  start)
    if ! command -v strata >/dev/null; then
      curl -fsSL --connect-timeout 15 --max-time 300 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o /tmp/strata_install.sh \
        && sh /tmp/strata_install.sh > "$WORK/logs/strata_install.log" 2>&1
      export PATH="$HOME/.local/bin:$HOME/.strata/bin:$PATH"
      command -v strata >/dev/null || { echo "strata install failed (see logs/strata_install.log)"; exit 1; }
    fi
    strata launch --help > "$WORK/logs/strata_help.txt" 2>&1 || true
    export CUDA_VISIBLE_DEVICES=$GPUS
    MODEL=$(cat "$WORK/model_path.txt")
    MDIR=$(dirname "$MODEL")
    nohup strata launch --family qwen4-35b-a3b --model "$MODEL_QUANT" --model-path "$MDIR" \
          --context 96k --parallel 3 --mtp off --gpu "$GPUS" --port "$PORT" --yes --no-tui > "$LOG" 2>&1 &
    echo $! > "$PIDFILE"
    for i in $(seq 1 180); do
      curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null && exit 0
      kill -0 "$(cat "$PIDFILE")" 2>/dev/null || { echo "strata exited: $(tail -3 "$LOG" | tr '\n' ' ')"; exit 1; }
      sleep 5
    done
    echo "strata timed out"; exit 1 ;;
  stop)
    kill "$(cat "$PIDFILE")" 2>/dev/null; pkill -f "strata" 2>/dev/null; sleep 8 ;;
esac
