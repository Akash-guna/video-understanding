#!/bin/bash
# Submit the whole AGQA data preparation as dependent Slurm jobs:
#
#   download videos (CPU) ─┐
#                          ├─> select videos + answer vocabulary (CPU)
#   download questions (CPU)┘        └─> SVT generation, NUM_SHARDS GPU tasks
#                                             └─> completeness check (CPU)
#
#   bash hpc/prepare_agqa.sh                    # all test-split videos, 8 GPU shards
#   MAX_VIDEOS=200 bash hpc/prepare_agqa.sh     # a seeded sample of 200 test videos
#   SKIP_DOWNLOAD=1 bash hpc/prepare_agqa.sh    # data already downloaded on a login node
#
# Settings (environment variables):
#   NUM_SHARDS=8      GPU array tasks; each loads the models once and takes every Nth video
#   MAX_PARALLEL=4    how many GPU tasks may run at the same time
#   SCOPE=test|all    test-split videos only (default), or every downloaded video
#   MAX_VIDEOS, SEED  optional seeded sample; matches eval_agqa --max-videos/--seed
#   CPU_PARTITION     partition for the CPU jobs (default: the cluster's default)
#   SKIP_DOWNLOAD=1   skip the two download jobs
#
# Prerequisites: bash hpc/setup.sh (container) and bash hpc/setup_svt_env.sh (detectors).
set -euo pipefail
cd "$(dirname "$0")/.."
source hpc/common.sh
mkdir -p logs data/agqa

export NUM_SHARDS="${NUM_SHARDS:-8}" SCOPE="${SCOPE:-test}" SEED="${SEED:-42}"
export MAX_VIDEOS="${MAX_VIDEOS:-}"
MAX_PARALLEL="${MAX_PARALLEL:-4}"
SVT_PYTHON="${SVT_PYTHON:-$SCRATCH_DIR/conda-envs/svt-generation/bin/python}"
[ -x "$SVT_PYTHON" ] || { echo "no SVT environment at $SVT_PYTHON; run hpc/setup_svt_env.sh" >&2; exit 1; }
[ -f "$SIF" ] || { echo "no container at $SIF; run hpc/setup.sh" >&2; exit 1; }

cpu=()
[ -n "${CPU_PARTITION:-}" ] && cpu=(--partition="$CPU_PARTITION")
submit() { local id; id=$(sbatch --parsable "$@"); echo "${id%%;*}"; }

after=()
if [ "${SKIP_DOWNLOAD:-0}" != 1 ]; then
  videos=$(submit ${cpu[@]+"${cpu[@]}"} hpc/agqa_download.sbatch videos)
  questions=$(submit ${cpu[@]+"${cpu[@]}"} hpc/agqa_download.sbatch questions)
  echo "download videos:    job $videos"
  echo "download questions: job $questions"
  after=(--dependency="afterok:$videos:$questions")
fi
select=$(submit ${cpu[@]+"${cpu[@]}"} ${after[@]+"${after[@]}"} hpc/agqa_select.sbatch)
echo "select videos:      job $select"
svt=$(submit --dependency="afterok:$select" \
  --array="0-$((NUM_SHARDS - 1))%$MAX_PARALLEL" hpc/agqa_svt.sbatch)
echo "generate SVTs:      job array $svt ($NUM_SHARDS shards, $MAX_PARALLEL at a time)"
check=$(submit ${cpu[@]+"${cpu[@]}"} --dependency="afterany:$svt" hpc/agqa_check.sbatch)
echo "check SVTs:         job $check"
echo
echo "Watch: squeue -u $USER    Logs: logs/agqa_*"
echo "If a step fails, later steps stay pending (DependencyNeverSatisfied); cancel them with"
echo "scancel, fix the cause and rerun this script: finished work is skipped."
