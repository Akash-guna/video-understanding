#!/bin/bash
# Sourced by the AGQA scripts after they cd to the folder they were submitted from.
# Stops early if that folder is not the repository root, or if it is outside /scratch:
# the data needs about 35 GB and home folders have small quotas.
# ALLOW_NON_SCRATCH=1 skips the /scratch check (e.g. a project folder with a large quota).

if [ ! -f hpc/common.sh ] || [ ! -d svt_agent ]; then
  echo "error: $PWD is not the video-understanding repository root." >&2
  echo "cd into your clone (e.g. /scratch/\$USER/video-understanding) and submit from there." >&2
  exit 1
fi
case "$(pwd -P)/" in
  /scratch/*) ;;
  *)
    if [ "${ALLOW_NON_SCRATCH:-0}" != 1 ]; then
      echo "error: this clone is at $(pwd -P), outside /scratch; the AGQA data (~35 GB)" >&2
      echo "would go there. Use your /scratch clone, or set ALLOW_NON_SCRATCH=1." >&2
      exit 1
    fi ;;
esac
