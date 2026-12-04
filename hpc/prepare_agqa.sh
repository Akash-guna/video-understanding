#!/bin/bash
# Submit the whole AGQA data preparation as dependent Slurm jobs. The three downloads run
# in parallel on CPU nodes (the 16 GB video zip itself over PARTS parallel connections),
# then GPU array tasks generate SVTs in parallel:
#
#   download videos (CPU) ──────┐
#                               ├─> select videos + answer vocabulary (CPU)
#   download questions (CPU) ───┘        └─> SVT generation, NUM_SHARDS GPU tasks
#   download Action Genome (CPU)                  ├─> completeness check (CPU)
#                                                 └─> back up SVTs (CPU)
#
#   bash hpc/prepare_agqa.sh                    # all test-split videos, 8 GPU shards
#   MAX_VIDEOS=200 bash hpc/prepare_agqa.sh     # a seeded sample of 200 test videos
#   SKIP_DOWNLOAD=1 bash hpc/prepare_agqa.sh    # data already downloaded on a login node
#
# Settings (environment variables):
#   NUM_SHARDS=8          GPU array tasks; each loads the models once and takes every Nth video
#   MAX_PARALLEL=4        how many GPU tasks may run at the same time
#   PARTS=8               parallel connections for the video download
#   SCOPE=test|all        test-split videos only (default), or every downloaded video
#   MAX_VIDEOS, SEED      optional seeded sample; matches eval_agqa --max-videos/--seed
#   CPU_PARTITION         override the CPU partition set in the scripts (n2c48m24)
#   SKIP_DOWNLOAD=1       skip the download jobs
#   SKIP_ACTION_GENOME=1  skip the Action Genome annotations (not needed for SVTs)
#   ARCHIVE_DIR           backup location (default /archive/$USER/..., else ~/video-understanding-backups)
#   SKIP_ARCHIVE=1        skip the backup job
#   FORCE=1               submit even if the free-space check fails
#
# Prerequisites: bash hpc/setup.sh (container) and bash hpc/setup_svt_env.sh (detectors).
set -euo pipefail
cd "$(dirname "$0")/.."
source hpc/agqa_guard.sh
source hpc/common.sh
mkdir -p logs data/agqa

export NUM_SHARDS="${NUM_SHARDS:-8}" SCOPE="${SCOPE:-test}" SEED="${SEED:-42}"
export MAX_VIDEOS="${MAX_VIDEOS:-}" PARTS="${PARTS:-8}"
[ -n "${ARCHIVE_DIR:-}" ] && export ARCHIVE_DIR
MAX_PARALLEL="${MAX_PARALLEL:-4}"
SVT_PYTHON="${SVT_PYTHON:-$SCRATCH_DIR/conda-envs/svt-generation/bin/python}"
[ -x "$SVT_PYTHON" ] || { echo "no SVT environment at $SVT_PYTHON; run hpc/setup_svt_env.sh" >&2; exit 1; }
[ -f "$SIF" ] || { echo "no container at $SIF; run hpc/setup.sh" >&2; exit 1; }

# ---- free-space check: only count downloads that are not finished yet ------------------
need_gb=5                                                   # SVTs and logs (rough)
done_file() { [ -f "data/agqa/$1/.download_complete" ]; }
if [ "${SKIP_DOWNLOAD:-0}" != 1 ]; then
  done_file videos || need_gb=$((need_gb + 33))             # 16.3 GB zip + unpacked copy
  done_file questions || need_gb=$((need_gb + 3))
  [ "${SKIP_ACTION_GENOME:-0}" = 1 ] || done_file action_genome || need_gb=$((need_gb + 1))
fi
free_gb=$(df -Pk data/agqa | awk 'NR == 2 {print int($4 / 1048576)}')
echo "free space on this filesystem: ${free_gb} GB; this run needs about ${need_gb} GB"
command -v myquota >/dev/null 2>&1 && myquota || true
if [ "$free_gb" -lt "$need_gb" ] && [ "${FORCE:-0}" != 1 ]; then
  echo "not enough free space; free some up or set FORCE=1 (a user quota may be lower)" >&2
  exit 1
fi

cpu=()
[ -n "${CPU_PARTITION:-}" ] && cpu=(--partition="$CPU_PARTITION")
submit() { local id; id=$(sbatch --parsable "$@"); echo "${id%%;*}"; }

after=()
if [ "${SKIP_DOWNLOAD:-0}" = 1 ]; then
  # Nothing waits on a download that is still running, so require finished ones.
  for what in videos questions; do
    [ -f "data/agqa/$what/.download_complete" ] || {
      echo "SKIP_DOWNLOAD=1, but data/agqa/$what is not finished downloading." >&2
      echo "Wait for its agqa-download job (squeue -u \$USER), or drop SKIP_DOWNLOAD=1." >&2
      exit 1; }
  done
fi
if [ "${SKIP_DOWNLOAD:-0}" != 1 ]; then
  videos=$(submit ${cpu[@]+"${cpu[@]}"} hpc/agqa_download.sbatch videos)
  questions=$(submit ${cpu[@]+"${cpu[@]}"} hpc/agqa_download.sbatch questions)
  echo "download videos:          job $videos ($PARTS connections)"
  echo "download questions:       job $questions"
  if [ "${SKIP_ACTION_GENOME:-0}" != 1 ]; then
    # Not needed for SVTs, so nothing waits on it.
    genome=$(submit ${cpu[@]+"${cpu[@]}"} hpc/agqa_download.sbatch action_genome)
    echo "download Action Genome:   job $genome"
  fi
  after=(--dependency="afterok:$videos:$questions")
fi
select=$(submit ${cpu[@]+"${cpu[@]}"} ${after[@]+"${after[@]}"} hpc/agqa_select.sbatch)
echo "select videos:            job $select"
svt=$(submit --dependency="afterok:$select" \
  --array="0-$((NUM_SHARDS - 1))%$MAX_PARALLEL" hpc/agqa_svt.sbatch)
echo "generate SVTs:            job array $svt ($NUM_SHARDS shards, $MAX_PARALLEL at a time)"
check=$(submit ${cpu[@]+"${cpu[@]}"} --dependency="afterany:$svt" hpc/agqa_check.sbatch)
echo "check SVTs:               job $check"
if [ "${SKIP_ARCHIVE:-0}" != 1 ]; then
  # afterany: back up whatever finished, even if some shards failed or timed out.
  archive=$(submit ${cpu[@]+"${cpu[@]}"} --dependency="afterany:$svt" hpc/agqa_archive.sbatch)
  echo "back up SVTs:             job $archive"
fi
echo
echo "Watch: squeue -u $USER    Logs: logs/agqa_*"
echo "If a step fails, later steps stay pending (DependencyNeverSatisfied); cancel them with"
echo "scancel, fix the cause and rerun this script: finished work is skipped."
