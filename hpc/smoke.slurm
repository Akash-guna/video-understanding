#!/bin/bash
# GPU smoke test as a batch job: start the 4B server, run 3 demo questions, stop.
# Same checks as `bash hpc/validate.sh --gpu`, without holding an interactive shell.
#
#   mkdir -p logs && sbatch hpc/smoke.slurm
#   MODEL_KEY=qwen35-9b TEXT_ONLY=0 sbatch hpc/smoke.slurm    # other model / image input on
#   tail -f logs/smoke_<jobid>.out
#
#SBATCH --job-name=svt-smoke
#SBATCH --gres=gpu:a100:1
#SBATCH --partition=c12m85-a100-1    # A100 40GB, gres gpu:a100:1
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=logs/smoke_%j.out

# sbatch runs a copy of this script, so locate the repo via the submit dir.
cd "${SLURM_SUBMIT_DIR:-.}"
bash hpc/validate.sh --gpu --offline
