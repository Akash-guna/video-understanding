#!/bin/bash
# Choose which AGQA videos get SVTs (data/agqa/svt_videos.txt) and build the answer
# vocabulary from the training split. CPU only; runs in the vLLM container's Python.
#
#   sbatch hpc/agqa_select.sbatch
#   SCOPE=all sbatch hpc/agqa_select.sbatch          # every video, not just the test split
#   MAX_VIDEOS=200 SEED=42 sbatch hpc/agqa_select.sbatch
#
#SBATCH --job-name=agqa-select
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=n2c48m24          # CPU; this cluster requires a partition
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/agqa_select_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
[ -f hpc/agqa_guard.sh ] || { echo "error: submit from the repository root (no hpc/ in $PWD)" >&2; exit 1; }
source hpc/agqa_guard.sh
source hpc/common.sh

for what in videos questions; do
  [ -f "data/agqa/$what/.download_complete" ] || {
    echo "data/agqa/$what has not finished downloading; run hpc/agqa_download.sbatch $what" >&2
    exit 1; }
done

args=(--scope "${SCOPE:-test}" --seed "${SEED:-42}")
[ -n "${MAX_VIDEOS:-}" ] && args+=(--max-videos "$MAX_VIDEOS")

$CT exec -B "$SCRATCH_DIR" "$SIF" python3 -m svt_agent.prepare_agqa "${args[@]}"
