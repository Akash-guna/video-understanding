#!/bin/bash
#SBATCH --job-name=generate-svt
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --export=NIL
#SBATCH --chdir=/scratch/nd3032/video-understanding
#SBATCH --output=/scratch/nd3032/video-understanding/logs/generate-svt-%j.out
#SBATCH --error=/scratch/nd3032/video-understanding/logs/generate-svt-%j.err

set -euo pipefail

export PATH="/scratch/nd3032/conda-envs/svt-generation/bin:/usr/local/bin:/usr/bin:/bin"
export PYTHONUNBUFFERED=1

/scratch/nd3032/conda-envs/svt-generation/bin/python \
  -m experiments.svt_generation.run \
  data/agqa/videos \
  --output-dir data/agqa/svt \
  --device cuda \
  --max-videos 10
