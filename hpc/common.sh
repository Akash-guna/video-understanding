#!/bin/bash
# Shared settings for the HPC scripts. Edit the paths at the top for your account.
# Sourced by setup.sh, serve.slurm and eval_grid.slurm.

export SCRATCH_DIR="${SCRATCH_DIR:-/scratch/$USER}"
# where this repo lives; defaults to wherever this file is, so the clone's folder name doesn't matter
export PROJ_DIR="${PROJ_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
# Cache locations owned by this project. They are set unconditionally, not taken from the
# shell, because a shell may export HF_HOME/TORCH_HOME for another project (e.g. from
# ~/.bashrc) and every job inherits them. Override only with the VU_* names.
export HF_HOME="${VU_HF_HOME:-$SCRATCH_DIR/hf}"                 # LLM weights (vLLM runs offline)
export TORCH_HOME="${VU_TORCH_HOME:-$PROJ_DIR/data/model_cache/rtmlib}"   # pose-model weights
export SIF="${SIF:-$SCRATCH_DIR/containers/vllm-openai.sif}"    # vLLM container image
# Pin a vLLM release once you find one that serves Qwen3.8 on A100; "latest" is a moving target.
export VLLM_IMAGE="${VLLM_IMAGE:-docker://vllm/vllm-openai:latest}"

# Apptainer on most clusters; older ones call it singularity.
if command -v apptainer >/dev/null 2>&1; then CT=apptainer; else CT=singularity; fi
export CT

# Packages that setup.sh adds to the container with `pip install --user` (PyAV, wandb) go to
# this project-only folder instead of ~/.local: ~/.local is read by every Python of the same
# version on the cluster, other projects' conda environments included, and packages there
# take priority over an environment's own. The container sees it as PYTHONUSERBASE.
# Ultralytics keeps one settings file per user (~/.config/Ultralytics) whose weights_dir is
# fixed by whichever project first ran it. Give this project its own, so the YOLO-World CLIP
# weights stay in data/model_cache/ (see hpc/cache_detector_weights.py).
export YOLO_CONFIG_DIR="${YOLO_CONFIG_DIR:-$PROJ_DIR/data/model_cache/ultralytics_config}"

export CONTAINER_PYUSER="${CONTAINER_PYUSER:-$SCRATCH_DIR/video-understanding-pyuser}"
if [ "$CT" = apptainer ]; then
  export APPTAINERENV_PYTHONUSERBASE="$CONTAINER_PYUSER"
else
  export SINGULARITYENV_PYTHONUSERBASE="$CONTAINER_PYUSER"
fi

# ONNX Runtime's CUDA provider (pose estimation) loads CUDA and cuDNN by name from the
# loader path. PyTorch's pip wheels ship those libraries under site-packages/nvidia/*/lib,
# which is not on that path, so without this ONNX Runtime silently falls back to the CPU.
# Usage: use_pip_cuda_libs <python>
use_pip_cuda_libs() {
  local dirs
  dirs=$("$1" -c 'import glob, os, sysconfig
print(":".join(sorted(glob.glob(os.path.join(sysconfig.get_paths()["purelib"], "nvidia", "*", "lib")))))' 2>/dev/null)
  if [ -n "$dirs" ]; then
    export LD_LIBRARY_PATH="$dirs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  else
    echo "warning: no pip CUDA libraries found for $1; ONNX Runtime may run on CPU" >&2
  fi
}

# ---- model presets -------------------------------------------------------
# MODEL_KEY picks the weights and the vLLM flags. Add rows as you go.
# All presets are sized for ONE A100 40 GB.
model_preset() {
  local key="$1"
  # Tool-call parsers per model card: Qwen3.5/3.6 use qwen3_coder, Qwen3.8 uses qwen3_xml.
  QWEN_FLAGS="--reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder"
  QWEN38_FLAGS="--reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_xml"
  case "$key" in
    qwen35-4b)   HF_REPO="Qwen/Qwen3.5-4B";  EXTRA="$QWEN_FLAGS"; MAXLEN=32768 ;;
    qwen35-9b)   HF_REPO="Qwen/Qwen3.5-9B";  EXTRA="$QWEN_FLAGS"; MAXLEN=32768 ;;
    # No official INT4 from Qwen. RedHatAI's is W4A16 compressed-tensors (llm-compressor), runs on Ampere.
    qwen38-27b-int4) HF_REPO="${QWEN38_INT4_REPO:-RedHatAI/Qwen3.8-27B-INT4}"
                 EXTRA="$QWEN38_FLAGS"; MAXLEN=32768 ;;
    # Community AWQ (4-bit, group 128); RedHatAI only has FP8/NVFP4 here, which don't fit or run on A100 40 GB.
    qwen36-35b-a3b-int4) HF_REPO="${QWEN36_MOE_INT4_REPO:-QuantTrio/Qwen3.6-35B-A3B-AWQ}"
                 EXTRA="$QWEN_FLAGS"; MAXLEN=16384 ;;
    # Gemma 4: check https://recipes.vllm.ai/Google/gemma-4-31B-it for the exact parser flags.
    gemma4-e4b)  HF_REPO="google/gemma-4-E4B-it"; EXTRA="--enable-auto-tool-choice ${GEMMA_TOOL_FLAGS:-}"; MAXLEN=32768 ;;
    *) echo "unknown MODEL_KEY '$key'" >&2; return 1 ;;
  esac
  export HF_REPO EXTRA MAXLEN
}

# TEXT_ONLY=1 (default) serves the planner without the vision encoder, freeing memory for
# KV cache. The planner never sees images; set TEXT_ONLY=0 to serve the image verifier.
export TEXT_ONLY="${TEXT_ONLY:-1}"

# Start vLLM in the background on this node; waits until it answers /health.
# Usage: start_vllm <MODEL_KEY> <PORT>
start_vllm() {
  local key="$1" port="$2"
  model_preset "$key" || return 1
  local mm_flags
  if [ "$TEXT_ONLY" = 1 ]; then mm_flags="--language-model-only"
  else mm_flags="--limit-mm-per-prompt {\"image\":8}"; fi
  mkdir -p "$PROJ_DIR/logs"
  local log="$PROJ_DIR/logs/vllm_${key}_${SLURM_JOB_ID:-local}.log"
  echo "starting vLLM: $HF_REPO on port $port (log: $log)"
  # shellcheck disable=SC2086
  $CT exec --nv -B "$SCRATCH_DIR" --env HF_HOME="$HF_HOME" --env HF_HUB_OFFLINE=1 "$SIF" \
    vllm serve "$HF_REPO" --served-model-name svt-llm --port "$port" \
      --max-model-len "$MAXLEN" --gpu-memory-utilization 0.92 \
      $mm_flags --enable-prefix-caching \
      $EXTRA > "$log" 2>&1 &
  VLLM_PID=$!
  export VLLM_PID
  for i in $(seq 1 180); do                       # up to 15 min for load + compile
    if curl -sf "http://localhost:$port/health" >/dev/null; then
      echo "vLLM up after $((i * 5)) s"; return 0
    fi
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
      echo "vLLM exited; last log lines:" >&2; tail -40 "$log" >&2; return 1
    fi
    sleep 5
  done
  echo "vLLM did not come up in time" >&2; tail -40 "$log" >&2; return 1
}
