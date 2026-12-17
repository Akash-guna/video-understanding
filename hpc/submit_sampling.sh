#!/bin/bash
# Submit from the project checkout. Both samplers share one vLLM server per job.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
export MODEL_KEY="${MODEL_KEY:-qwen35-4b}" SEED="${SEED:-42}"
export THINKING=off QUESTIONS_PER_VIDEO=1 VARIANTS="uniform adaptive"
export EXTRA_ARGS="--max-steps 10 --max-images-sent 15"
export OUT_ROOT=results/agqa_sampling
smoke=$(SAMPLING_SMOKE=1 MAX_VIDEOS=3 sbatch --parsable --job-name=sampling-smoke --time=00:45:00 hpc/eval_agqa.slurm)
echo "Smoke job $smoke"
MAX_VIDEOS="${MAX_VIDEOS:-100}" sbatch --dependency="afterok:${smoke%%;*}" \
    --kill-on-invalid-dep=yes --job-name=sampling-eval --time=06:00:00 hpc/eval_agqa.slurm
