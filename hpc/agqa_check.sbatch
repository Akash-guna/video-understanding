#!/bin/bash
# Check that every listed video has a finished SVT. Writes the missing ids to
# data/agqa/svt_missing.txt and exits nonzero if any are missing. CPU only.
#
#   sbatch hpc/agqa_check.sbatch        # or: bash hpc/agqa_check.sbatch
#
#SBATCH --job-name=agqa-check
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=n2c48m24          # CPU; this cluster requires a partition
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/agqa_check_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
[ -f hpc/agqa_guard.sh ] || { echo "error: submit from the repository root (no hpc/ in $PWD)" >&2; exit 1; }
source hpc/agqa_guard.sh
source hpc/common.sh

$CT exec -B "$SCRATCH_DIR" "$SIF" python3 - <<'PY'
from pathlib import Path

from experiments.svt_generation.pipeline import is_complete_svt

listed = Path("data/agqa/svt_videos.txt").read_text().split()
missing = [v for v in listed if not is_complete_svt(Path("data/agqa/svt") / f"{v}.svt.jsonl")]
Path("data/agqa/svt_missing.txt").write_text("".join(f"{v}\n" for v in missing))
print(f"SVTs complete: {len(listed) - len(missing)} / {len(listed)}")
failures = Path("data/agqa/svt/failures.jsonl")
if failures.exists():
    lines = failures.read_text().splitlines()
    print(f"{len(lines)} logged failures (latest last):")
    print("\n".join(lines[-5:]))
if missing:
    print("missing ids written to data/agqa/svt_missing.txt; resubmit hpc/agqa_svt.sbatch "
          "with the same array and NUM_SHARDS to resume")
    raise SystemExit(1)
print("all listed videos have SVTs")
PY
