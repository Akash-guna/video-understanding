#!/usr/bin/env bash
# Run the same 100 questions in three modes, keeping job 85064's files separate.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
export MODEL_KEY=qwen35-4b MAX_VIDEOS=100 QUESTIONS_PER_VIDEO=1 SEED=42 THINKING=off
export VARIANTS="examples compressed guided"
export OUT_ROOT="${OUT_ROOT:-results/agqa_compression_v2}"
export EXTRA_ARGS="--max-steps 10 --max-images-sent 15"
job=$(sbatch --parsable --time=06:00:00 hpc/eval_agqa.slurm)
echo "Submitted AGQA job ${job%%;*}"
echo "Check progress with python3 hpc/check_eval.py ${job%%;*}"
echo "Comparison after completion: $OUT_ROOT/qwen35-4b_v100x1_s42_think-off/examples-compressed-guided.md"
