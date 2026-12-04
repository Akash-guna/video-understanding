#!/bin/bash
# One-time: create the Python environment for SVT generation (YOLO-World + RTMPose) on
# scratch and download its model weights. Run on a node WITH internet (login node).
#
#   bash hpc/setup_svt_env.sh
#   SVT_ENV_DIR=/scratch/$USER/envs/svt bash hpc/setup_svt_env.sh   # other location
#
# hpc/agqa_svt.sbatch uses $SCRATCH_DIR/conda-envs/svt-generation/bin/python unless
# SVT_PYTHON is set.
set -euo pipefail
source "$(dirname "$0")/common.sh"
cd "$PROJ_DIR"

ENV_DIR="${SVT_ENV_DIR:-$SCRATCH_DIR/conda-envs/svt-generation}"
if [ ! -x "$ENV_DIR/bin/python" ]; then
  if command -v conda >/dev/null 2>&1; then
    conda create -y -p "$ENV_DIR" python=3.11
  elif command -v python3.11 >/dev/null 2>&1; then
    python3.11 -m venv "$ENV_DIR"
  else
    echo "need conda or python3.11 on PATH; try 'module avail anaconda' then 'module load ...'" >&2
    exit 1
  fi
fi
PY="$ENV_DIR/bin/python"
"$PY" -m pip install --upgrade pip
# PyPI's Linux PyTorch wheels include CUDA, which YOLO-World needs on the GPU.
"$PY" -m pip install torch torchvision
"$PY" -m pip install -r experiments/svt_generation/requirements.txt
# Swap the CPU ONNX Runtime for the CUDA build so pose estimation also uses the GPU.
# Both packages install the same onnxruntime module, so removing the CPU one deletes files
# the GPU one needs: uninstall both and reinstall the GPU build. This also repairs the
# environment on reruns, where the requirements above bring the CPU build back.
if "$PY" -m pip show onnxruntime >/dev/null 2>&1; then
  "$PY" -m pip uninstall -y onnxruntime onnxruntime-gpu
  "$PY" -m pip install "onnxruntime-gpu>=1.17,<2"
fi
# ONNX Runtime's CUDA plugin also needs cuRAND, which PyTorch's wheels do not ship (PyTorch
# itself does not use it). Without it, pose estimation silently falls back to the CPU.
cuda_major=$("$PY" -c 'import torch; print((torch.version.cuda or "").split(".")[0])')
case "$cuda_major" in
  13) "$PY" -m pip install "nvidia-curand>=10.4,<11" ;;
  12) "$PY" -m pip install "nvidia-curand-cu12" ;;
  *)  echo "warning: unexpected torch CUDA version '$cuda_major'; install cuRAND yourself" >&2 ;;
esac
# gdown fetches the Action Genome annotations from their public Google Drive folder.
"$PY" -m pip install "gdown>=5"

# Fetch the weights now, since GPU nodes may have no internet. They are cached under
# data/model_cache/ with this project's own Ultralytics settings (YOLO_CONFIG_DIR).
"$PY" hpc/cache_detector_weights.py
echo "SVT environment ready: $PY"
