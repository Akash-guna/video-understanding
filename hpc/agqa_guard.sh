#!/bin/bash
# Sourced by the AGQA scripts after they cd to the folder they were submitted from.
# Stops early if that folder is not the repository root, or if data/ would land outside
# /scratch: the data needs about 35 GB and home folders have small quotas.
#
# The repository itself may live anywhere (e.g. your home folder); point data/ at scratch:
#   mkdir -p /scratch/$USER/video-understanding-data
#   ln -s /scratch/$USER/video-understanding-data data
#
# ALLOW_NON_SCRATCH=1 skips the data check (e.g. a project folder with a large quota).

if [ ! -f hpc/common.sh ] || [ ! -d svt_agent ]; then
  echo "error: $PWD is not the video-understanding repository root." >&2
  echo "cd into your clone and submit from there." >&2
  exit 1
fi
if [ -e data ]; then data_real=$(cd data && pwd -P); else data_real="$(pwd -P)/data"; fi
case "$data_real/" in
  "${DATA_ROOT_PREFIX:-/scratch/}"*) ;;
  *)
    if [ "${ALLOW_NON_SCRATCH:-0}" != 1 ]; then
      echo "error: data/ is $data_real, outside /scratch; the AGQA data (~35 GB) would go" >&2
      echo "there. Point data/ at scratch from the repository root:" >&2
      echo "  mkdir -p /scratch/\$USER/video-understanding-data" >&2
      echo "  [ -d data ] && mv data/* /scratch/\$USER/video-understanding-data/ && rmdir data" >&2
      echo "  ln -s /scratch/\$USER/video-understanding-data data" >&2
      echo "or set ALLOW_NON_SCRATCH=1 to use data/ where it is." >&2
      exit 1
    fi ;;
esac
