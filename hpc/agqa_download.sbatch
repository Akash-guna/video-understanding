#!/bin/bash
# Download and unpack one AGQA input. CPU only; needs internet.
#
#   sbatch hpc/agqa_download.sbatch videos      # Charades 480p videos (16.3 GB zip, 9,848 mp4)
#   sbatch hpc/agqa_download.sbatch questions   # AGQA 2.0 balanced questions (142 MB zip)
#
# If compute nodes have no internet, run the same file with bash on a login or
# data-transfer node instead:  bash hpc/agqa_download.sbatch videos
# Reruns are safe: downloads resume, and finished inputs are skipped.
# Set KEEP_ZIPS=1 to keep the archives after unpacking (default: delete them).
#
#SBATCH --job-name=agqa-download
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=logs/agqa_download_%j.out

set -euo pipefail
# sbatch runs a copy of this script, so locate the repo via the submit dir.
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"

WHAT="${1:?usage: agqa_download.sbatch videos|questions}"
ROOT=data/agqa
ZIPS="$ROOT/downloads"
mkdir -p "$ZIPS" logs

case "$WHAT" in
  videos)
    URL="${VIDEOS_URL:-https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/Charades_v1_480.zip}"
    DEST="$ROOT/videos"; MEMBERS=("Charades_v1_480/*.mp4")
    EXPECTED_FILES="${EXPECTED_VIDEOS:-9848}" ;;
  questions)
    URL="${QUESTIONS_URL:-https://agqa-decomp.cs.washington.edu/data/agqa2/AGQA_balanced.zip}"
    DEST="$ROOT/questions"
    MEMBERS=("AGQA_balanced/train_balanced.txt" "AGQA_balanced/test_balanced.txt")
    EXPECTED_FILES=2 ;;
  *) echo "unknown input '$WHAT'; use videos or questions" >&2; exit 2 ;;
esac

DONE="$DEST/.download_complete"
if [ -f "$DONE" ]; then
  echo "$WHAT already prepared in $DEST ($(cat "$DONE")); delete $DONE to redo"; exit 0
fi
command -v unzip >/dev/null || { echo "unzip is not on PATH" >&2; exit 1; }

ZIP="$ZIPS/$(basename "$URL")"
EXPECTED_BYTES=$(curl -sIL --max-time 60 "$URL" | tr -d '\r' \
  | awk 'tolower($1)=="content-length:" {n=$2} END {print n}')
[ -n "$EXPECTED_BYTES" ] || { echo "cannot reach $URL" >&2; exit 1; }
echo "$WHAT: $URL ($EXPECTED_BYTES bytes) -> $ZIP"

size() { if [ -f "$1" ]; then wc -c < "$1" | tr -d " "; else echo 0; fi; }
if [ "$(size "$ZIP")" != "$EXPECTED_BYTES" ]; then
  # -C - resumes a partial file; --retry covers transient network errors.
  curl -fL --retry 10 --retry-delay 15 --retry-all-errors -C - -o "$ZIP" "$URL"
fi
[ "$(size "$ZIP")" = "$EXPECTED_BYTES" ] || {
  echo "size mismatch: got $(size "$ZIP"), expected $EXPECTED_BYTES; rerun to resume" >&2
  exit 1
}

echo "unpacking into $DEST"
mkdir -p "$DEST"
# -j drops the archive's top folder; -o overwrites half-written files from an earlier run.
unzip -q -o -j "$ZIP" "${MEMBERS[@]}" -d "$DEST"

FOUND=$(find "$DEST" -maxdepth 1 -type f ! -name '.*' | wc -l)
if [ "$FOUND" -lt "$EXPECTED_FILES" ]; then
  echo "only $FOUND of $EXPECTED_FILES files unpacked" >&2; exit 1
fi
echo "$FOUND files, $(date -Iseconds)" > "$DONE"
[ "${KEEP_ZIPS:-0}" = 1 ] || rm -f "$ZIP"
echo "$WHAT ready: $FOUND files in $DEST"
