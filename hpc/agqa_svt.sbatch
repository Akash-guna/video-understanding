#!/bin/bash
# Generate SVTs for the videos in data/agqa/svt_videos.txt, one shard per array task.
# Each task loads the detectors once and processes every NUM_SHARDS-th listed video.
#
#   sbatch --array=0-7%4 --export=ALL,NUM_SHARDS=8 hpc/agqa_svt.sbatch
#
# Reruns skip finished SVTs, so resubmitting the same array resumes after a timeout.
# Usually submitted by hpc/prepare_agqa.sh.
#
#SBATCH --job-name=agqa-svt
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1    # A100 40GB, gres gpu:a100:1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --output=logs/agqa_svt_%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
[ -f hpc/agqa_guard.sh ] || { echo "error: submit from the repository root (no hpc/ in $PWD)" >&2; exit 1; }
source hpc/agqa_guard.sh
source hpc/common.sh

SVT_PYTHON="${SVT_PYTHON:-$SCRATCH_DIR/conda-envs/svt-generation/bin/python}"
NUM_SHARDS="${NUM_SHARDS:-${SLURM_ARRAY_TASK_COUNT:-1}}"
SHARD="${SLURM_ARRAY_TASK_ID:-0}"
LIST=data/agqa/svt_videos.txt
[ -x "$SVT_PYTHON" ] || { echo "no SVT Python at $SVT_PYTHON; run hpc/setup_svt_env.sh" >&2; exit 1; }
[ -s "$LIST" ] || { echo "$LIST is missing; run hpc/agqa_select.sbatch first" >&2; exit 1; }

echo "shard $SHARD of $NUM_SHARDS on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
export PYTHONUNBUFFERED=1
use_pip_cuda_libs "$SVT_PYTHON"   # lets ONNX Runtime run pose estimation on the GPU
# This project's Ultralytics settings, so CLIP is read from data/model_cache/ (no download).
"$SVT_PYTHON" hpc/cache_detector_weights.py --settings-only

"$SVT_PYTHON" -m experiments.svt_generation.run data/agqa/videos \
  --video-list "$LIST" \
  --output-dir data/agqa/svt \
  --device cuda \
  --shard-index "$SHARD" \
  --num-shards "$NUM_SHARDS"
