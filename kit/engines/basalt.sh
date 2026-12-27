#!/usr/bin/env bash
# Basalt hook. Basalt runs only on Blackwell (RTX 50 series, CUDA 13, glibc 2.38). On other cards it
# records "needs Blackwell" as the result. Two cards use Basalt's "peer" GPU mode.
ACTION=$1; GPUS=$2; PORT=$3
source "$(dirname "$0")/../config.env"
B="$WORK/basalt"; LOG="$WORK/logs/basalt_${GPUS/,/_}.log"; PIDFILE=/tmp/basalt.pid
case "$ACTION" in
  start)
    CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | cut -d. -f1)
    [ "${CC:-0}" -ge 12 ] || { echo "Basalt needs a Blackwell GPU (RTX 50 series); this card is not supported"; exit 1; }
    if [ ! -x "$B/bin/basalt" ]; then
      git clone -q https://github.com/jesdga95/basalt "$B" && (cd "$B" && cmake --workflow --preset release) > "$WORK/logs/basalt_build.log" 2>&1 \
        || { echo "basalt build failed (see logs/basalt_build.log)"; exit 1; }
    fi
    [ -f "$B/models/Qwen4-35B-A3B-NVFP4.basalt" ] || hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir "$B/models" > "$WORK/logs/basalt_download.log" 2>&1
    MODE=$([ "$GPUS" = "0" ] && echo "" || echo ', "gpu-mode": "peer"')
    cat > "$B/bench_config.json" <<JSON
{ "models": [{ "model": "models/Qwen4-35B-A3B-NVFP4.basalt", "gpu": "$GPUS"$MODE, "kv": "int8", "max-context": 98304 }],
  "server": { "port": $PORT } }
JSON
    (cd "$B" && nohup bin/basalt serve --config bench_config.json > "$LOG" 2>&1 & echo $! > "$PIDFILE")
    for i in $(seq 1 180); do
      curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null && exit 0
      kill -0 "$(cat "$PIDFILE")" 2>/dev/null || { echo "basalt exited: $(tail -3 "$LOG" | tr '\n' ' ')"; exit 1; }
      sleep 5
    done
    echo "basalt timed out"; exit 1 ;;
  stop)
    kill "$(cat "$PIDFILE")" 2>/dev/null; sleep 8 ;;
esac
