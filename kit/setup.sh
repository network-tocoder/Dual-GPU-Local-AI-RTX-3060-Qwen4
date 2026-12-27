#!/usr/bin/env bash
# Installs everything on a fresh Ubuntu + CUDA machine. Safe to re-run.
set -euo pipefail
cd "$(dirname "$0")"; source config.env
mkdir -p "$WORK"/{models,results,logs}
log(){ echo "[setup $(date +%H:%M:%S)] $*" | tee -a "$WORK/logs/setup.log"; }

log "system packages"
apt-get update -qq && apt-get install -y -qq git cmake build-essential python3-pip curl pciutils unzip >/dev/null
pip install -q --break-system-packages huggingface_hub hf_transfer matplotlib 2>/dev/null || pip install -q huggingface_hub hf_transfer matplotlib
export HF_HUB_ENABLE_HF_TRANSFER=1
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')
JOBS=$(( $(nproc) / 2 )); [ "$JOBS" -lt 4 ] && JOBS=4
ARCH="-DCMAKE_CUDA_ARCHITECTURES=$CC"

# downloads run in the background while the engines build
log "starting downloads in the background"
( hf download "$MODEL_REPO" --include "*${MODEL_QUANT}*" --local-dir "$WORK/models" > "$WORK/logs/download_gguf.log" 2>&1 || \
  huggingface-cli download "$MODEL_REPO" --include "*${MODEL_QUANT}*" --local-dir "$WORK/models" >> "$WORK/logs/download_gguf.log" 2>&1 ) &
DL_GGUF=$!
if [ "${CC:0:2}" -ge 12 ] 2>/dev/null; then
  ( mkdir -p "$WORK/basalt" && git clone -q https://github.com/jesdga95/basalt "$WORK/basalt" 2>/dev/null; \
    cd "$WORK/basalt" && cmake --workflow --preset release > "$WORK/logs/basalt_build.log" 2>&1; \
    hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir "$WORK/basalt/models" > "$WORK/logs/basalt_download.log" 2>&1 ) &
  BASALT=$!
fi
( curl -fsSL --connect-timeout 15 --max-time 300 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o /tmp/strata_install.sh \
  && sh /tmp/strata_install.sh > "$WORK/logs/strata_install.log" 2>&1 ) &
STRATA=$!

python3 -c "import torch" 2>/dev/null || { log "installing PyTorch for the link test"; pip install -q --break-system-packages torch 2>/dev/null || pip install -q torch || log "torch install failed: link test will be skipped"; }
log "GPUs:"; nvidia-smi --query-gpu=index,name,memory.total,pcie.link.gen.max,pcie.link.width.max --format=csv | tee -a "$WORK/logs/setup.log"

if [ ! -x "$WORK/llama.cpp/build/bin/llama-server" ]; then
  log "building llama.cpp ($LLAMA_CPP_REF) with CUDA"
  rm -rf "$WORK/llama.cpp"
  git clone -q --depth 1 -b "$LLAMA_CPP_REF" https://github.com/ggml-org/llama.cpp "$WORK/llama.cpp"
  ( cmake -S "$WORK/llama.cpp" -B "$WORK/llama.cpp/build" -DGGML_CUDA=ON $ARCH -DCMAKE_BUILD_TYPE=Release >/dev/null && \
    cmake --build "$WORK/llama.cpp/build" --config Release -j"$JOBS" --target llama-server >/dev/null ) &
  B1=$!
fi

if [ "${BUILD_IK:-0}" = "1" ] && [ ! -x "$WORK/ik_llama.cpp/build/bin/llama-server" ]; then
  log "building ik_llama.cpp with CUDA"
  rm -rf "$WORK/ik_llama.cpp"
  git clone -q --depth 1 https://github.com/ikawrakow/ik_llama.cpp "$WORK/ik_llama.cpp" && \
  ( cmake -S "$WORK/ik_llama.cpp" -B "$WORK/ik_llama.cpp/build" -DGGML_CUDA=ON $ARCH -DCMAKE_BUILD_TYPE=Release >/dev/null && \
    cmake --build "$WORK/ik_llama.cpp/build" --config Release -j"$JOBS" --target llama-server >/dev/null ) &
  B2=$!
fi

if [ "${BUILD_AVALON:-0}" = "1" ] && [ ! -x "$WORK/avalon/build/bin/llama-server" ]; then
  log "building Avalon with CUDA"
  rm -rf "$WORK/avalon"
  ( git clone -q --depth 1 https://github.com/freriadoc/Avalon "$WORK/avalon" && \
    cmake -S "$WORK/avalon" -B "$WORK/avalon/build" -DGGML_CUDA=ON $ARCH -DCMAKE_BUILD_TYPE=Release > "$WORK/logs/avalon_build.log" 2>&1 && \
    cmake --build "$WORK/avalon/build" --config Release -j"$JOBS" --target llama-server >> "$WORK/logs/avalon_build.log" 2>&1 ) &
  B3=$!
fi

log "waiting for builds"
[ -n "${B1:-}" ] && { wait $B1 || { log "llama.cpp build FAILED"; exit 1; }; }
[ -n "${B2:-}" ] && { wait $B2 || log "ik_llama.cpp build failed: it will be skipped"; }
[ -n "${B3:-}" ] && { wait $B3 || log "Avalon build failed: it will be skipped (see logs/avalon_build.log)"; }
log "llama.cpp: $("$WORK/llama.cpp/build/bin/llama-server" --version 2>&1 | head -1)"
log "waiting for downloads"
wait $DL_GGUF || log "GGUF download reported an error (see logs/download_gguf.log)"
[ -n "${BASALT:-}" ] && { wait $BASALT || log "basalt prep reported an error: the hook will retry"; }
wait $STRATA || log "strata install reported an error: the hook will retry"
MODEL=$(find "$WORK/models" -name "*${MODEL_QUANT}*.gguf" | sort | head -1)
[ -n "$MODEL" ] || { log "model not found after download"; exit 1; }
echo "$MODEL" > "$WORK/model_path.txt"
log "model: $MODEL ($(du -sh "$(dirname "$MODEL")" | cut -f1))"
log "setup done"
