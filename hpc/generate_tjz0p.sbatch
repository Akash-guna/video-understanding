#!/bin/bash
#SBATCH --job-name=svt-tjz0p
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --export=NIL
#SBATCH --chdir=/scratch/nd3032/video-understanding
#SBATCH --output=/scratch/nd3032/video-understanding/logs/svt-tjz0p-%j.out
#SBATCH --error=/scratch/nd3032/video-understanding/logs/svt-tjz0p-%j.err

set -euo pipefail

export PATH="/scratch/nd3032/conda-envs/svt-generation/bin:/usr/local/bin:/usr/bin:/bin"
export PYTHONUNBUFFERED=1

SVT_PYTHON="/scratch/nd3032/conda-envs/svt-generation/bin/python"

echo "Node: $(hostname)"
echo "Python: $SVT_PYTHON"
nvidia-smi

"$SVT_PYTHON" - <<'PY'
from importlib.util import find_spec
import torch
import onnxruntime

print("rtmlib:", find_spec("rtmlib"))
print("PyTorch CUDA:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
print("ONNX providers:", onnxruntime.get_available_providers())
PY

"$SVT_PYTHON" -m experiments.svt_generation.run \
  data/agqa/videos/TJZ0P.mp4 \
  --output-dir data/agqa/svt-test \
  --device cuda \
  --max-frames 100 \
  --force
