#!/usr/bin/env bash
# Run on the local machine with the same SSH destination used for HPC login.
set -euo pipefail
host=${1:?Usage: bash hpc/pull_agqa.sh user@login-host [remote-project-directory]}
project=${2:-/scratch/ar9799/video-understanding}
cd "$(dirname "$0")/.."
dest=results/hpc
mkdir -p "$dest"
rsync -rtvz -e ssh \
  --include='/logs/' --include='/logs/eval_agqa_*.out' --exclude='/logs/*' \
  --include='/results/' --include='/results/agqa*/' --exclude='/results/*' \
  --include='/results/agqa*/**/' \
  --include='manifest.json' --include='summary.json' --include='per_question.jsonl' \
  --include='*.svt.json' --include='*.video.json' --include='*.md' --include='*.log' \
  --exclude='*' "$host:${project%/}/" "$dest/"
find "$dest/results" -name per_question.jsonl -exec wc -l {} +
find "$dest/results" -name base-examples-meta.md -print -exec cat {} +
