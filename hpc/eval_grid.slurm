#!/bin/bash
# Requirement-2 grid for ONE model: every prompt variant x thinking mode, one server start.
# Submit once per model size; results accumulate in results/grid.csv.
#
#   for m in qwen35-4b qwen35-9b qwen38-27b-int4; do MODEL_KEY=$m sbatch hpc/eval_grid.slurm; done
#
#SBATCH --job-name=svt-grid
#SBATCH --gres=gpu:a100:1
#SBATCH --partition=c12m85-a100-1    # A100 40GB, gres gpu:a100:1
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/grid_%j.out

set -euo pipefail
# sbatch runs a copy of this script, so locate the repo via the submit dir.
source "${SLURM_SUBMIT_DIR:-.}/hpc/common.sh"
MODEL_KEY="${MODEL_KEY:?set MODEL_KEY}"
DEVSET="${DEVSET:-data/demo_devset.jsonl}"
SVT_MODE="${SVT_MODE:-tracked}"
PROMPTS="${PROMPTS:-zero fewshot}"
THINKING="${THINKING:-off low xhigh}"
PORT=$((8000 + SLURM_JOB_ID % 1000))

cd "$PROJ_DIR"
start_vllm "$MODEL_KEY" "$PORT"
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT

for p in $PROMPTS; do
  for t in $THINKING; do
    echo "=== $MODEL_KEY prompt=$p thinking=$t ==="
    $CT exec -B "$SCRATCH_DIR" "$SIF" python3 -m svt_agent.eval_queries \
      --devset "$DEVSET" --base-url "http://localhost:$PORT/v1" --model svt-llm \
      --svt-mode "$SVT_MODE" --tag "$MODEL_KEY" --prompt "$p" --thinking "$t" \
      --out results || echo "run failed: $p/$t"
  done
done
column -s, -t < results/grid.csv | tail -n +1
