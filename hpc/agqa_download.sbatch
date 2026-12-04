#!/bin/bash
# Download and unpack one AGQA input. CPU only; needs internet.
#
#   sbatch hpc/agqa_download.sbatch videos          # Charades 480p videos (16.3 GB zip, 9,848 mp4)
#   sbatch hpc/agqa_download.sbatch questions       # AGQA 2.0 balanced questions (142 MB zip)
#   sbatch hpc/agqa_download.sbatch action_genome   # Action Genome frame annotations (Drive folder)
#
# The video zip is fetched over PARTS parallel connections (default 8), each resuming its
# own byte range, then reassembled and CRC-checked before unpacking.
# If compute nodes have no internet, run the same file with bash on a login or
# data-transfer node instead:  bash hpc/agqa_download.sbatch videos
# Reruns are safe: downloads resume, and finished inputs are skipped.
# KEEP_ZIPS=1 keeps the archives after unpacking (default: delete them).
#
# Licences: Charades is for non-commercial research use only; do not republish the videos.
#
#SBATCH --job-name=agqa-download
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=n2c48m24          # CPU; this cluster requires a partition
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=logs/agqa_download_%j.out

set -euo pipefail
# sbatch runs a copy of this script, so locate the repo via the submit dir.
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
[ -f hpc/agqa_guard.sh ] || { echo "error: submit from the repository root (no hpc/ in $PWD)" >&2; exit 1; }
source hpc/agqa_guard.sh

WHAT="${1:?usage: agqa_download.sbatch videos|questions|action_genome}"
ROOT=data/agqa
ZIPS="$ROOT/downloads"
mkdir -p "$ZIPS" logs
PARTS="${PARTS:-8}"

case "$WHAT" in
  videos)
    URL="${VIDEOS_URL:-https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/Charades_v1_480.zip}"
    DEST="$ROOT/videos"; MEMBERS=("Charades_v1_480/*.mp4")
    EXPECTED_FILES="${EXPECTED_VIDEOS:-9848}" ;;
  questions)
    URL="${QUESTIONS_URL:-https://agqa-decomp.cs.washington.edu/data/agqa2/AGQA_balanced.zip}"
    DEST="$ROOT/questions"
    MEMBERS=("AGQA_balanced/train_balanced.txt" "AGQA_balanced/test_balanced.txt")
    EXPECTED_FILES=2; PARTS=1 ;;
  action_genome)
    URL="${ACTION_GENOME_URL:-https://drive.google.com/drive/folders/1LGGPK_QgGbh9gH9SDFv_9LIhBliZbZys}"
    DEST="$ROOT/action_genome"; EXPECTED_FILES=5 ;;
  *) echo "unknown input '$WHAT'; use videos, questions or action_genome" >&2; exit 2 ;;
esac

DONE="$DEST/.download_complete"
if [ -f "$DONE" ]; then
  echo "$WHAT already prepared in $DEST ($(cat "$DONE")); delete $DONE to redo"; exit 0
fi
mkdir -p "$DEST"

count_files() { find "$DEST" -maxdepth 1 -type f ! -name '.*' | wc -l | tr -d ' '; }
finish() {
  local found; found=$(count_files)
  if [ "$found" -lt "$EXPECTED_FILES" ]; then
    echo "only $found of $EXPECTED_FILES files in $DEST" >&2; exit 1
  fi
  echo "$found files, $(date -Iseconds)" > "$DONE"
  echo "$WHAT ready: $found files in $DEST"
}

# ---- Action Genome: a public Google Drive folder, fetched with gdown -------------------
if [ "$WHAT" = action_genome ]; then
  source hpc/common.sh
  SVT_PYTHON="${SVT_PYTHON:-$SCRATCH_DIR/conda-envs/svt-generation/bin/python}"
  "$SVT_PYTHON" -m gdown --version >/dev/null 2>&1 || {
    echo "gdown is missing; rerun hpc/setup_svt_env.sh (it installs gdown)" >&2; exit 1; }
  # Drive sometimes rate-limits popular files; if so, wait and rerun this job.
  "$SVT_PYTHON" -m gdown --folder "$URL" -O "$DEST" --continue --retries 5
  finish; exit 0
fi

# ---- zip archives over HTTP ----------------------------------------------------------
command -v unzip >/dev/null || { echo "unzip is not on PATH" >&2; exit 1; }
ZIP="$ZIPS/$(basename "$URL")"
TOTAL=$(curl -sIL --max-time 60 "$URL" | tr -d '\r' \
  | awk 'tolower($1)=="content-length:" {n=$2} END {print n}')
[ -n "$TOTAL" ] || { echo "cannot reach $URL" >&2; exit 1; }
size() { if [ -f "$1" ]; then wc -c < "$1" | tr -d ' '; else echo 0; fi; }
echo "$WHAT: $URL ($TOTAL bytes, $PARTS connections) -> $ZIP"

# Fetch bytes [start, end] into $part, appending after whatever an earlier attempt got.
# Retries are done here, not with curl --retry, which would rewrite the range from the
# start into an appended file.
fetch_range() {
  local part=$1 start=$2 end=$3 want have attempt
  want=$((end - start + 1))
  for attempt in $(seq 1 20); do
    have=$(size "$part")
    [ "$have" -eq "$want" ] && return 0
    [ "$have" -gt "$want" ] && { echo "$part is larger than its range; deleting" >&2; rm -f "$part"; continue; }
    curl -fsS --max-time 7200 -r "$((start + have))-$end" "$URL" >> "$part" \
      || { echo "$part: attempt $attempt failed; retrying" >&2; sleep $((attempt * 5)); }
  done
  [ "$(size "$part")" -eq "$want" ]
}

if [ "$(size "$ZIP")" != "$TOTAL" ]; then
  if [ "$PARTS" -le 1 ]; then
    fetch_range "$ZIP" 0 $((TOTAL - 1))
  else
    chunk=$(( (TOTAL + PARTS - 1) / PARTS ))
    pids=()
    for i in $(seq 0 $((PARTS - 1))); do
      start=$((i * chunk)); end=$((start + chunk - 1))
      [ "$end" -ge "$TOTAL" ] && end=$((TOTAL - 1))
      [ "$start" -gt "$end" ] && continue
      fetch_range "$ZIP.part$i" "$start" "$end" & pids+=($!)
    done
    failed=0
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    [ "$failed" = 0 ] || { echo "some ranges did not finish; rerun to resume" >&2; exit 1; }
    echo "reassembling $PARTS parts"
    for i in $(seq 0 $((PARTS - 1))); do
      [ -f "$ZIP.part$i" ] && cat "$ZIP.part$i"
    done > "$ZIP.tmp"
    mv "$ZIP.tmp" "$ZIP"
    rm -f "$ZIP".part*
  fi
fi
[ "$(size "$ZIP")" = "$TOTAL" ] || {
  echo "size mismatch: got $(size "$ZIP"), expected $TOTAL; delete $ZIP and rerun" >&2; exit 1; }

echo "checking archive integrity (CRC of every member)"
unzip -tq "$ZIP" >/dev/null || { echo "$ZIP is corrupt; delete it and rerun" >&2; exit 1; }
echo "unpacking into $DEST"
# -j drops the archive's top folder; -o overwrites half-written files from an earlier run.
unzip -q -o -j "$ZIP" "${MEMBERS[@]}" -d "$DEST"
finish
[ "${KEEP_ZIPS:-0}" = 1 ] || rm -f "$ZIP"
