#!/bin/bash
# Back up the expensive outputs (SVTs, video list, answer vocabulary) to permanent storage,
# because scratch deletes files that go unused for a while. CPU only. Goes to
# /archive/$USER if the cluster has it, else ~/video-understanding-backups.
# Videos and questions are not backed up: hpc/agqa_download.sbatch can fetch them again.
#
#   sbatch hpc/agqa_archive.sbatch
#   ARCHIVE_DIR=/some/permanent/dir sbatch hpc/agqa_archive.sbatch
#
# Restore later from the repository root:
#   tar -xzf <ARCHIVE_DIR>/agqa_svt_<timestamp>.tar.gz
#
#SBATCH --job-name=agqa-archive
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=n2c48m24          # CPU; this cluster requires a partition
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=logs/agqa_archive_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
[ -f hpc/agqa_guard.sh ] || { echo "error: submit from the repository root (no hpc/ in $PWD)" >&2; exit 1; }
source hpc/agqa_guard.sh

# Permanent storage: /archive where the cluster has it, otherwise the home folder (not purged
# like scratch; the compressed SVTs are a few hundred MB for the full AGQA test split).
if [ -z "${ARCHIVE_DIR:-}" ]; then
  if [ -d "/archive/$USER" ]; then ARCHIVE_DIR="/archive/$USER/video-understanding"
  else ARCHIVE_DIR="$HOME/video-understanding-backups"; fi
fi
if ! mkdir -p "$ARCHIVE_DIR" 2>/dev/null; then
  echo "cannot create $ARCHIVE_DIR; set ARCHIVE_DIR to a permanent location" >&2; exit 1
fi
items=()
for item in data/agqa/svt data/agqa/svt_videos.txt data/agqa/questions/answer_vocabulary.json; do
  [ -e "$item" ] && items+=("$item")
done
[ -d data/agqa/svt ] || { echo "data/agqa/svt does not exist; nothing to archive" >&2; exit 1; }

name="agqa_svt_$(date +%Y%m%d_%H%M%S).tar.gz"
# Write to a temporary name first so a cut-off job never leaves a truncated archive.
tar -czf "$ARCHIVE_DIR/.$name.part" "${items[@]}"
mv "$ARCHIVE_DIR/.$name.part" "$ARCHIVE_DIR/$name"
echo "archived $(find data/agqa/svt -name '*.svt.jsonl' | wc -l | tr -d ' ') SVTs -> $ARCHIVE_DIR/$name ($(du -h "$ARCHIVE_DIR/$name" | cut -f1))"
